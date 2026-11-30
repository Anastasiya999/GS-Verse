using System.Collections.Generic;
using UnityEngine;
using GaussianSplatting.Shared;
using Unity.Mathematics;
using Unity.Collections;
using System;
using Unity.Jobs;
using Unity.Burst;

// IInPlaceGpuDeformer: stretch objects use the in-place GPU update; GSBase then runs OnUpdate on a fixed-step clock.
public class SplatSegmentedDeformate : MonoBehaviour, IDeformable, IInPlaceGpuDeformer, IDragStrengthProvider
{
    public float springForce = 20f;
    [Tooltip("Pull strength for this object (force = hand movement x strength x trigger). " +
             "0 = use the Default Drag Strength of MeshStretcherController.")]
    [SerializeField] private float _objectDragStrength = 0f;
    public float objectDragStrength => _objectDragStrength;
    float uniformScale = 1f;
    public float damping = 5f;
    NativeArray<float3> vertexVelocities;

    // Fixed-step physics: drag forces received since the last physics step (their sum = total hand movement in that step)
    private bool _hasPendingForce;
    private Vector3 _pendingForce;   // world space
    private Vector3 _pendingPoint;   // world space, latest

    private readonly List<Action> _deferredCleanup = new List<Action>();

    [SerializeField] private float returnFinishEpsilon = 1e-4f;

    [SerializeField] private GSVerseSegmented _gsVerse;


    void Awake()
    {


        try
        {
            if (_gsVerse != null)
            {
                _gsVerse.OnInitVertices += Initialize;
                _gsVerse.OnUpdate += UpdateMesh;
                _gsVerse.RegisterInPlaceGpuDeformer(); // GSVerseSegmented may be on another GameObject

                if (_gsVerse.originalVertices.IsCreated && _gsVerse.mesh != null)
                {
                    Initialize(_gsVerse.mesh.vertices);
                }
                else
                {
                    Debug.Log("GSVerse exists but not initialized yet; waiting for OnInitVertices.");
                }

            }
        }
        catch (Exception ex)
        {
            RunDeferredCleanup();
            throw ex;
        }

    }

    // deltaTime: Time.deltaTime on the original path, the fixed step (1/referenceFps) on the fast path.
    void UpdateMesh(float deltaTime)
    {
        if (_gsVerse == null) return;
        bool fixedStep = _gsVerse.usesFixedStepPhysics;

        // Fast path: apply the drag forces collected since the last step, as one force over this step.
        if (fixedStep && _hasPendingForce)
        {
            ApplyDeformingForce(_pendingPoint, _pendingForce, deltaTime);
            _hasPendingForce = false;
            _pendingForce = Vector3.zero;
            _gsVerse.needsRebuild = true;
        }

        if (ForceModeManager.Instance.CurrentForceMode == ForceMode.Drag)
        {
            var displacedVertices = _gsVerse.GetDisplacedVertices();
            var originalVertices = _gsVerse.originalVertices;
            var selectedVertexWeights = _gsVerse.selectedVertexWeights;
            var selectedVertexIndices = _gsVerse.selectedVertexIndices;
            var maxPointLocal = _gsVerse.maxPointLocal;
            var minPointLocal = _gsVerse.minPointLocal;

            if (!displacedVertices.IsCreated || !originalVertices.IsCreated || !vertexVelocities.IsCreated)
                return;


            var springJob = new VertexSpringJobSelected
            {
                deltaTime = deltaTime,
                springForce = springForce,
                damping = damping,
                uniformScale = _gsVerse.uniformScale,
                displacedVertices = displacedVertices,
                originalVertices = originalVertices,
                vertexVelocities = vertexVelocities,
                selectedVertexWeights = selectedVertexWeights,
                selectedVertexIndices = selectedVertexIndices,
                topY = maxPointLocal.y,
                bottomY = minPointLocal.y
            };
            JobHandle handle = springJob.Schedule(selectedVertexIndices.Length, 64);
            handle.Complete();

            // Fast path: the spring moved the vertices in this step, so upload them.
            // (On the original path AddDeformingForce sets needsRebuild every frame instead.)
            if (fixedStep) _gsVerse.needsRebuild = true;
        }


        if (ForceModeManager.Instance.CurrentForceMode == ForceMode.None)
        {
            _gsVerse.needsRebuild = ReturnToOriginalShapeSelected(deltaTime);
        }

    }


    public void Initialize(Vector3[] vertices)
    {
        int vertexCount = vertices.Length;

        if (vertexVelocities.IsCreated)
        {
            try { vertexVelocities.Dispose(); } catch (Exception e) { Debug.LogWarning($"Error disposing previous vertexVelocities: {e.Message}"); }
            vertexVelocities = default;
        }

        vertexVelocities = new NativeArray<float3>(vertexCount, Allocator.Persistent);
        RegisterNativeCleanup(() => { if (vertexVelocities.IsCreated) vertexVelocities.Dispose(); });

        for (int i = 0; i < vertexCount; i++)
        {
            vertexVelocities[i] = new float3(0, 0, 0);
        }
    }

    private void OnDestroy()
    {
        // Unsubscribe events to avoid dangling references / callbacks after destroy
        if (_gsVerse != null)
        {
            _gsVerse.OnInitVertices -= Initialize;
            _gsVerse.OnUpdate -= UpdateMesh;
        }

        // Use single cleanup path — run deferred cleanups (they will dispose vertexVelocities)
        RunDeferredCleanup();

        // Safety: ensure vertexVelocities is disposed even if it wasn't registered (defensive)
        if (vertexVelocities.IsCreated)
        {
            try { vertexVelocities.Dispose(); } catch (Exception e) { Debug.LogWarning($"Error disposing vertexVelocities in OnDestroy: {e.Message}"); }
            vertexVelocities = default;
        }
    }


    private void RegisterNativeCleanup(Action cleanupAction)
    {
        if (cleanupAction != null) _deferredCleanup.Add(cleanupAction);
    }

    private void RunDeferredCleanup()
    {
        for (int i = _deferredCleanup.Count - 1; i >= 0; --i)
        {
            try { _deferredCleanup[i]?.Invoke(); }
            catch (Exception e) { Debug.LogWarning($"Cleanup action failed: {e.Message}"); }
        }
        _deferredCleanup.Clear();
    }

    bool ReturnToOriginalShapeSelected(float deltaTime)
    {
        var displaced = _gsVerse.GetDisplacedVertices();
        var original = _gsVerse.GetOriginalVertices();
        var selectedVertexIndices = _gsVerse.selectedVertexIndices;
        float maxDispSq = 0f;
        for (int i = 0; i < selectedVertexIndices.Length; i++)
        {
            int index = selectedVertexIndices[i];
            float3 diff = displaced[index] - original[index];
            float dsq = math.lengthsq(diff);
            if (dsq > maxDispSq) maxDispSq = dsq;
            displaced[index] = Vector3.Lerp(displaced[index], original[index], deltaTime * 5f);
        }

        return maxDispSq > returnFinishEpsilon * returnFinishEpsilon;
    }


    [BurstCompile]
    public struct VertexSpringJobSelected : IJobParallelFor
    {
        public float deltaTime;
        public float springForce;
        public float damping;
        public float uniformScale;

        public float topY;
        public float bottomY;

        [NativeDisableParallelForRestriction] public NativeArray<float3> displacedVertices;
        [NativeDisableParallelForRestriction] public NativeArray<float3> originalVertices;
        [NativeDisableParallelForRestriction] public NativeArray<float3> vertexVelocities;

        [ReadOnly] public NativeArray<float> selectedVertexWeights;
        [ReadOnly] public NativeArray<int> selectedVertexIndices;

        const float kWeightEps = 1e-3f;   // clamp threshold
        const float kVelEpsSq = 1e-10f;  // tiny velocity^2

        public void Execute(int index)
        {
            int i = selectedVertexIndices[index];
            float w = selectedVertexWeights[index];

            float3 v = vertexVelocities[i];
            if (v.x != 0f && v.y != 0f && v.z != 0f)
            {
                // If weight is ~0, hard-freeze the vertex
                if (w <= kWeightEps)
                {
                    vertexVelocities[i] = float3.zero;
                    displacedVertices[i] = originalVertices[i];
                    return;
                }

                // displacement in local space
                float3 disp = (displacedVertices[i] - originalVertices[i]) * uniformScale;

                // apply spring only (scaled by weight)
                v -= disp * (springForce * w) * deltaTime;

                // DAMPING SHOULD NOT BE SCALED BY WEIGHT (or make it stronger near bottom)
                v *= 1f - damping * deltaTime;

                // integrate position **scaled by weight** so bottom moves less
                float3 vWeighted = v * w;
                displacedVertices[i] += vWeighted * (deltaTime / uniformScale);

                // optionally store weighted velocity to kill carry-over near bottom
                vertexVelocities[i] = (math.lengthsq(vWeighted) < kVelEpsSq) ? float3.zero : vWeighted;

            }

        }
    }


    [BurstCompile]
    struct AddDeformingForceJobSelected : IJobParallelFor
    {

        [NativeDisableParallelForRestriction] public NativeArray<float3> displacedVertices;
        [NativeDisableParallelForRestriction] public NativeArray<float3> vertexVelocities;
        [ReadOnly] public NativeArray<int> selectedVertexIndices;

        [ReadOnly] public Vector3 pointLocal;
        [ReadOnly] public Vector3 force;
        [ReadOnly] public float uniformScale;
        [ReadOnly] public float deltaTime;

        public void Execute(int index)
        {
            int i = selectedVertexIndices[index];
            if (force == Vector3.zero)
            {
                vertexVelocities[i] = Vector3.zero;
            }
            else
            {
                Vector3 pointToVertex = displacedVertices[i] - (float3)pointLocal;
                float attenuation = 1f / (1f + pointToVertex.sqrMagnitude);
                Vector3 appliedForce = force * attenuation * deltaTime;
                vertexVelocities[i] += (float3)appliedForce;
            }
        }
    }



    public void AddDeformingForce(Vector3 point, Vector3 force)
    {
        if (_gsVerse != null && _gsVerse.usesFixedStepPhysics)
        {
            // Collect until the next physics step: the sum equals the hand movement over that step,
            // which makes the drag independent of the render frame rate.
            _pendingForce += force;
            _pendingPoint = point;
            _hasPendingForce = true;
            return;
        }

        if (ApplyDeformingForce(point, force, Time.deltaTime))
            _gsVerse.needsRebuild = true;
    }

    private bool ApplyDeformingForce(Vector3 point, Vector3 force, float deltaTime)
    {
        Vector3 pointLocal = transform.InverseTransformPoint(point);
        Vector3 forceLocal = transform.InverseTransformDirection(force);

        var displacedVertices = _gsVerse.displacedVertices;
        var originalVertices = _gsVerse.originalVertices;
        var selectedVertexIndices = _gsVerse.selectedVertexIndices;

        if (!displacedVertices.IsCreated || !originalVertices.IsCreated || !vertexVelocities.IsCreated)
        {
            Debug.Log($"not adding force | disp:{displacedVertices.IsCreated} orig:{originalVertices.IsCreated} vel:{vertexVelocities.IsCreated}");
            return false;
        }


        var job = new AddDeformingForceJobSelected
        {
            displacedVertices = displacedVertices,
            vertexVelocities = vertexVelocities,
            selectedVertexIndices = selectedVertexIndices,
            pointLocal = pointLocal,
            force = forceLocal,
            uniformScale = uniformScale,
            deltaTime = deltaTime
        };

        JobHandle handle = job.Schedule(selectedVertexIndices.Length, 64);
        handle.Complete();
        return true;
    }

    public void AddPressForce(Vector3 point, Vector3 pressNormal)
    {


    }


}
