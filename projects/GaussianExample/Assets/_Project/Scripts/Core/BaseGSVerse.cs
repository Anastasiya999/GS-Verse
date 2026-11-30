using System;
using System.Collections.Generic;
using UnityEngine;
using Unity.Collections;
using Unity.Mathematics;
using Unity.Jobs;
using GaussianSplatting.Runtime;
using GaussianSplatting.Runtime.GaMeS;
using GaussianSplatting.Shared;
using GaussianSplatting.Runtime.Utils;

/// <summary>
/// Marker for deformers that want the in-place GPU update (fast path).
/// Press deformation (SplatPressDeformate) and stretch deformation (SplatDeformate, SplatSegmentedDeformate) opt in.
/// Stretch deformers run their physics in OnUpdate, which on the fast path is driven by a fixed-step clock
/// (see GSBase "Fixed-step physics"), so their spring/damping feel matches the original rebuild path.
/// A deformer on another GameObject opts in with GSBase.RegisterInPlaceGpuDeformer().
/// </summary>
public interface IInPlaceGpuDeformer { }

public class GSBase : MonoBehaviour
{
    public event Action<Vector3[]> OnInitVertices;
    public event Action<float> OnUpdate;
    protected GaussianSplatRenderer _splatRenderer;
    protected GaussianGaMeSSplatAsset _asset;
    protected GaussianSplatRuntimeAssetCreator _creator;

    protected bool _needsRebuild = false;
    public bool needsRebuild
    {
        get => _needsRebuild;
        set => _needsRebuild = value;
    }

    protected float _uniformScale = 1f;
    public float uniformScale => _uniformScale;

    // Decoded data
    protected NativeArray<float3> _decodedAlphasNative;
    protected NativeArray<float> _decodedScalesNative;
    protected Mesh _mesh;
    public Mesh mesh => _mesh;

    // Runtime arrays
    public NativeArray<float3> displacedVertices => _displacedVertices;
    public NativeArray<float3> originalVertices => _originalVertices;
    public NativeArray<float3> GetDisplacedVertices() => _displacedVertices;
    public NativeArray<float3> GetOriginalVertices() => _originalVertices;
    protected NativeArray<float3> _displacedVertices;
    protected NativeArray<float3> _originalVertices;

    protected NativeArray<int> _triangles;
    protected NativeArray<InputSplatData> _inputSplatsData;
    protected NativeArray<InputSplatData> _runTimeInputSplatsData;
    protected NativeArray<float3> _xyzValues;
    protected NativeArray<quaternion> _rotations;
    protected NativeArray<float3> _scalings;
    protected NativeArray<float3> _faceVertices;

    protected JobHandle createAssetJobHandle;
    protected bool isCreateAssetJobActive = false;
    protected int numberPtsPerTriangle = 3;
    protected readonly List<Action> _deferredCleanup = new List<Action>();

    [Tooltip("For objects with a deformer that opts in (press or stretch): update splat pos/rot/scale directly in the existing GPU buffers instead of rebuilding the whole asset. Turn off for the original rebuild path.")]
    [SerializeField] private bool useInPlaceGpuUpdate = true;

    [Header("Fixed-step physics (fast path only)")]
    [Tooltip("Run OnUpdate (the deformers' physics) on a fixed clock instead of once per rendered frame. " +
             "The original rebuild path ran one physics step every second frame (the other frame was spent on the rebuild); " +
             "a fixed clock reproduces that feel independently of the render frame rate.")]
    [SerializeField] private bool useFixedStepPhysics = true;
    [Tooltip("Frame rate the original interaction was designed for (VR headset refresh). One physics step uses dt = 1 / referenceFps.")]
    [SerializeField] private float referenceFps = 72f;
    [Tooltip("One physics step every N reference frames. 2 reproduces the original rebuild path.")]
    [Min(1)][SerializeField] private int framesPerPhysicsStep = 2;

    // Fast-path state
    private bool _inPlaceGpuUpdateEnabled;           // useInPlaceGpuUpdate && a deformer opted in
    private NativeArray<int> _identityFaceIndices;   // 0..faceCount-1 for full mode, created lazily
    private bool _injectedAssetKeepsSplatOrder;      // last injected asset was created without Morton reorder
    private float _physicsAccumulator;               // fixed-step clock

    /// <summary>
    /// True when OnUpdate runs on the fixed-step clock (dt = 1/referenceFps). Deformers then accumulate
    /// AddDeformingForce calls and apply their sum in the next OnUpdate, so the drag does not depend on the frame rate.
    /// </summary>
    public bool usesFixedStepPhysics => useFixedStepPhysics && _inPlaceGpuUpdateEnabled;

    /// <summary>
    /// Opt in to the in-place GPU update from a deformer that is not on this GameObject (GetComponent would not find it).
    /// Safe to call before or after initialization: if the current asset was built with Morton reorder, it is rebuilt
    /// once without it so the fast path can be used.
    /// </summary>
    public void RegisterInPlaceGpuDeformer()
    {
        if (!useInPlaceGpuUpdate || _inPlaceGpuUpdateEnabled)
            return;
        _inPlaceGpuUpdateEnabled = true;
        if (_asset != null && _inputSplatsData.IsCreated && !isCreateAssetJobActive && !_injectedAssetKeepsSplatOrder)
            CreateAsset();
    }

    #region Unity lifecycle
    private void Awake()
    {
        InitializeSafely();
    }

    public void UpdateMesh()
    {
        _mesh.SetVertices(_displacedVertices);
    }

    private void Update()
    {
        if (isCreateAssetJobActive)
        {
            if (createAssetJobHandle.IsCompleted)
            {
                createAssetJobHandle.Complete();

                CreateAsset();

                _xyzValues.Dispose();
                _rotations.Dispose();
                _scalings.Dispose();
                _faceVertices.Dispose();

                isCreateAssetJobActive = false;
            }
            return;
        }

        if (usesFixedStepPhysics)
        {
            // Fixed clock: one physics step of dt = 1/referenceFps every framesPerPhysicsStep reference frames,
            // independent of the render frame rate. Uploads happen only after a step changed the shape.
            float stepDt = 1f / math.max(1f, referenceFps);
            float stepPeriod = stepDt * framesPerPhysicsStep;
            _physicsAccumulator += Time.deltaTime;
            int steps = 0;
            while (_physicsAccumulator >= stepPeriod && steps < 4)
            {
                _physicsAccumulator -= stepPeriod;
                OnUpdate?.Invoke(stepDt);
                steps++;
            }
            if (steps == 4) _physicsAccumulator = 0f; // very long frame: drop the backlog instead of spiralling
        }
        else
        {
            OnUpdate?.Invoke(Time.deltaTime);
        }


        if (!isCreateAssetJobActive && _needsRebuild)
        {
            if (CanUseInPlaceGpuUpdate(out var faceIndices))
            {
                // Fast path: one Burst pass straight into the GPU buffers, no asset rebuild.
                // If the renderer isn't ready yet (GPU resources not created), retry next frame.
                if (GaMeSUtils.TryUpdateSplatsFromMesh(_splatRenderer, _displacedVertices, _triangles, faceIndices,
                        _decodedAlphasNative, _decodedScalesNative, numberPtsPerTriangle))
                {
                    _needsRebuild = false;
                    OnSplatsUpdatedInPlace();
                }
            }
            else
            {
                mesh.SetVertices(_displacedVertices);
                ScheduleAssetRebuild();
                _needsRebuild = false;
            }
        }
    }

    /// <summary>
    /// Which mesh faces own splats, in splat order (face t owns splats t*ptsPerFace .. t*ptsPerFace+ptsPerFace-1).
    /// Full mode: every face (identity). Override for modes that only use a subset of faces.
    /// </summary>
    protected virtual bool TryGetSplatFaceIndices(out NativeArray<int> faceIndices)
    {
        if (!_identityFaceIndices.IsCreated)
            _identityFaceIndices = GaMeSUtils.CreateIdentityFaceIndices(_asset.splatCount, numberPtsPerTriangle, _triangles.Length / 3, Allocator.Persistent);
        faceIndices = _identityFaceIndices;
        return true;
    }

    bool CanUseInPlaceGpuUpdate(out NativeArray<int> faceIndices)
    {
        faceIndices = default;
        if (!_inPlaceGpuUpdateEnabled || !_injectedAssetKeepsSplatOrder || _splatRenderer == null || !_splatRenderer.SupportsInPlaceDeformUpdate)
            return false;
        if (!TryGetSplatFaceIndices(out faceIndices) || !faceIndices.IsCreated)
            return false;
        // splat layout must match the injected asset exactly, otherwise use the old full rebuild
        return faceIndices.Length * numberPtsPerTriangle == _inputSplatsData.Length;
    }

    /// <summary>Called after the splats were updated in place. Keeps the CPU mesh in sync (used e.g. by colliders).</summary>
    protected virtual void OnSplatsUpdatedInPlace()
    {
        _mesh.SetVertices(_displacedVertices);
    }
    void InitializeRendererAndAsset()
    {

        _splatRenderer = gameObject.GetComponent<GaussianSplatRenderer>();
        if (_splatRenderer == null) throw new InvalidOperationException("GaussianSplatRenderer not found.");

        if (!(_splatRenderer.asset is GaussianGaMeSSplatAsset asset))
            throw new InvalidOperationException("SplatRenderer.asset is not a GaussianGaMeSSplatAsset or is null.");

        _asset = asset;

        numberPtsPerTriangle = _asset.numberOfSplatsPerFace;
        if (numberPtsPerTriangle <= 0) throw new InvalidOperationException("Invalid numberOfSplatsPerFace.");
    }

    protected virtual void ScheduleAssetRebuild()
    {
        _faceVertices = SplatMathUtils.GetMeshFaceVerticesNative(gameObject, _displacedVertices, _triangles, Allocator.Persistent);
        _xyzValues = GaMeSUtils.CreateXYZData(_decodedAlphasNative, _faceVertices, _asset.splatCount / numberPtsPerTriangle, numberPtsPerTriangle);
        (_rotations, _scalings) = GaMeSUtils.CreateScaleRotationData(_faceVertices, _decodedScalesNative, numberPtsPerTriangle);


        var job = new GaMeSUtils.CreateAssetDataJob()
        {
            m_InputPos = _xyzValues,
            m_InputRot = _rotations,
            m_InputScale = _scalings,
            m_Output = _inputSplatsData,
            m_PrevOutput = _runTimeInputSplatsData,

        };
        createAssetJobHandle = job.Schedule(_xyzValues.Length, 8192);

        isCreateAssetJobActive = true;
    }

    protected virtual void OnDestroyCleanup()
    {
        DisposeIfCreated(ref _inputSplatsData);
        DisposeIfCreated(ref _runTimeInputSplatsData);

        // Main job outputs & temporaries
        DisposeIfCreated(ref _xyzValues);
        DisposeIfCreated(ref _rotations);
        DisposeIfCreated(ref _scalings);
        DisposeIfCreated(ref _faceVertices);

        // Decoded raw data
        DisposeIfCreated(ref _decodedAlphasNative);
        DisposeIfCreated(ref _decodedScalesNative);

        // Mesh arrays last (they are more fundamental)
        DisposeIfCreated(ref _triangles);
        DisposeIfCreated(ref _displacedVertices);
        DisposeIfCreated(ref _originalVertices);

        // Fast-path helpers
        DisposeIfCreated(ref _identityFaceIndices);
    }

    private void OnDestroy()
    {
        try
        {
            if (isCreateAssetJobActive)
            {
                try
                {
                    createAssetJobHandle.Complete();
                }
                catch (Exception ex)
                {
                    Debug.LogWarning($"Failed to complete createAssetJobHandle in OnDestroy: {ex.Message}");
                }
                isCreateAssetJobActive = false;
            }
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"Error while completing jobs in OnDestroy: {ex.Message}");
        }

        OnDestroyCleanup();

        RunDeferredCleanup();
    }
    #endregion

    #region Initialization
    public void InitializeSafely()
    {
        // GetComponent works regardless of Awake order, so this is known before the first asset is created.
        // A deformer on another GameObject may already have registered (RegisterInPlaceGpuDeformer) - keep that.
        _inPlaceGpuUpdateEnabled = useInPlaceGpuUpdate && (_inPlaceGpuUpdateEnabled || GetComponent<IInPlaceGpuDeformer>() != null);

        InitializeRendererAndAsset();

        DecodeAssetData();

        LoadAndSetupMesh();

        CreateRuntimeBuffers();
        // 7) Create runtime input splats data creator (validate pointCloudPath)
        _creator = new GaussianSplatRuntimeAssetCreator();
        if (string.IsNullOrEmpty(_asset.pointCloudPath))
            throw new InvalidOperationException("pointCloudPath on GaussianGaMeSSplatAsset is null or empty.");

        _runTimeInputSplatsData = _creator.CreateAsset(_asset.pointCloudPath);

        RegisterNativeCleanup(() => { if (_runTimeInputSplatsData.IsCreated) _runTimeInputSplatsData.Dispose(); });

        InitializeFullMode();

        OnInitVertices?.Invoke(_mesh.vertices);
    }

    void DecodeAssetData()
    {
        var alphaBytes = _asset.alphaData.bytes;
        var scaleBytes = _asset.scaleData.bytes;
        int faceCountEstimate = _asset.splatCount / numberPtsPerTriangle;
        if (faceCountEstimate <= 0) throw new InvalidOperationException("Calculated face count is zero.");

        _decodedAlphasNative = GaMeSUtils.DecodeAlphasToNativeFloat3(alphaBytes, faceCountEstimate, numberPtsPerTriangle, Allocator.Persistent);
        RegisterNativeCleanup(() => { if (_decodedAlphasNative.IsCreated) _decodedAlphasNative.Dispose(); });

        _decodedScalesNative = GaMeSUtils.DecodeScalesToNative(scaleBytes, _asset.splatCount, _asset.scaleFormat, Allocator.Persistent);
        RegisterNativeCleanup(() => { if (_decodedScalesNative.IsCreated) _decodedScalesNative.Dispose(); });
    }

    protected virtual void LoadAndSetupMesh()
    {
        // 4) Load source mesh and attach transformed mesh to our MeshFilter
        var loaded = Resources.Load<GameObject>(_asset.objPath);
        if (loaded == null) throw new InvalidOperationException($"Resources.Load failed for path '{_asset.objPath}'.");

        var child = loaded.transform.childCount > 0 ? loaded.transform.GetChild(0) : null;
        if (child == null) throw new InvalidOperationException("Loaded object has no child to get MeshFilter from.");

        var meshFilter = child.GetComponent<MeshFilter>();
        if (meshFilter == null || meshFilter.sharedMesh == null) throw new InvalidOperationException("Source MeshFilter missing.");

        // Create a unique, runtime-only copy of the mesh
        Mesh meshCopy = Instantiate(meshFilter.sharedMesh);

        // Apply any transforms your utility needs
        meshCopy = GaMeSUtils.TransformMesh(meshCopy, _asset.useMeshLeftHandedCS);

        // Assign it to your new MeshFilter
        MeshFilter addedMeshFilter = gameObject.AddComponent<MeshFilter>();
        addedMeshFilter.mesh = meshCopy;

        _mesh = addedMeshFilter.mesh;

        foreach (var mr in GetComponentsInChildren<MeshRenderer>())
            if (mr != null) mr.enabled = false;

        _uniformScale = transform.localScale.y;
    }

    void CreateRuntimeBuffers()
    {
        var verts = _mesh.vertices;
        var tris = _mesh.triangles;

        if (verts == null || verts.Length == 0)
            throw new InvalidOperationException("Deforming mesh has no vertices.");
        if (tris == null || tris.Length == 0)
            throw new InvalidOperationException("Deforming mesh has no triangles.");

        int vertexCount = verts.Length;
        int triangleCount = tris.Length;

        _originalVertices = new NativeArray<float3>(vertexCount, Allocator.Persistent);
        RegisterNativeCleanup(() => { if (_originalVertices.IsCreated) _originalVertices.Dispose(); });

        _displacedVertices = new NativeArray<float3>(vertexCount, Allocator.Persistent);
        RegisterNativeCleanup(() => { if (_displacedVertices.IsCreated) _displacedVertices.Dispose(); });

        _triangles = new NativeArray<int>(triangleCount, Allocator.Persistent);
        RegisterNativeCleanup(() => { if (_triangles.IsCreated) _triangles.Dispose(); });

        for (int i = 0; i < vertexCount; i++)
        {
            float3 v = verts[i];
            _originalVertices[i] = v;
            _displacedVertices[i] = v;
        }

        for (int i = 0; i < triangleCount; i++)
            _triangles[i] = tris[i];
    }


    protected virtual void InitializeFullMode()
    {

        Transform meshTransform = transform;

        var vertexSet = new HashSet<int>();

        for (int i = 0; i < _triangles.Length; i += 3)
        {
            int i0 = _triangles[i];
            int i1 = _triangles[i + 1];
            int i2 = _triangles[i + 2];

            Vector3 v0 = meshTransform.TransformPoint(_originalVertices[i0]);
            Vector3 v1 = meshTransform.TransformPoint(_originalVertices[i1]);
            Vector3 v2 = meshTransform.TransformPoint(_originalVertices[i2]);

            var v0y = _originalVertices[i0].y;
            var v1y = _originalVertices[i1].y;
            var v2y = _originalVertices[i2].y;

            vertexSet.Add(i0); vertexSet.Add(i1); vertexSet.Add(i2);
        }

        _faceVertices = SplatMathUtils.GetMeshFaceVerticesNative(gameObject, _displacedVertices, _triangles, Allocator.Persistent);
        RegisterNativeCleanup(() => { if (_faceVertices.IsCreated) _faceVertices.Dispose(); });

        _xyzValues = GaMeSUtils.CreateXYZData(_decodedAlphasNative, _faceVertices, _asset.splatCount / numberPtsPerTriangle, numberPtsPerTriangle);
        RegisterNativeCleanup(() => { if (_xyzValues.IsCreated) _xyzValues.Dispose(); });

        (_rotations, _scalings) = GaMeSUtils.CreateScaleRotationData(_faceVertices, _decodedScalesNative, numberPtsPerTriangle);
        RegisterNativeCleanup(() => { if (_rotations.IsCreated) _rotations.Dispose(); if (_scalings.IsCreated) _scalings.Dispose(); });

        _inputSplatsData = new NativeArray<InputSplatData>(_splatRenderer.asset.splatCount, Allocator.Persistent);
        RegisterNativeCleanup(() => { if (_inputSplatsData.IsCreated) _inputSplatsData.Dispose(); });

        var job = new GaMeSUtils.CreateAssetDataJob()
        {
            m_InputPos = _xyzValues,
            m_InputRot = _rotations,
            m_InputScale = _scalings,
            m_PrevOutput = _runTimeInputSplatsData,
            m_Output = _inputSplatsData
        };

        createAssetJobHandle = job.Schedule(_xyzValues.Length, 8192);
        createAssetJobHandle.Complete();

        CreateAsset();
    }

    protected unsafe void CreateAsset()
    {
        if (_creator != null && _asset)
        {
            // Without Morton reorder GPU splat i == _inputSplatsData[i], which the in-place GPU update requires.
            // Objects without the fast path keep the original Morton reorder.
            bool keepSplatOrder = _inPlaceGpuUpdateEnabled;
            var newAsset = _creator.CreateAsset("new asset", _inputSplatsData, _asset.alphaData, _asset.scaleData, _asset.pointCloudPath, reorderMorton: !keepSplatOrder);
            _splatRenderer.InjectAsset(newAsset);
            _injectedAssetKeepsSplatOrder = keepSplatOrder;

        }
    }
    #endregion

    #region Helpers & cleanup

    protected void RegisterNativeCleanup(Action cleanupAction)
    {
        if (cleanupAction != null) _deferredCleanup.Add(cleanupAction);
    }

    protected void RunDeferredCleanup()
    {
        for (int i = _deferredCleanup.Count - 1; i >= 0; --i)
        {
            try { _deferredCleanup[i]?.Invoke(); }
            catch (Exception e) { Debug.LogWarning($"Cleanup action failed: {e.Message}"); }
        }
        _deferredCleanup.Clear();
    }

    protected void DisposeIfCreated<T>(ref NativeArray<T> array) where T : struct
    {
        try
        {
            if (array.IsCreated) array.Dispose();
        }
        catch (Exception e)
        {
            Debug.LogWarning($"Error disposing NativeArray<{typeof(T).Name}>: {e.Message}");
        }
        finally { array = default; }
    }
    #endregion
}

