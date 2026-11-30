using UnityEngine;
public class GSVerse : GSBase
{
    MeshCollider meshCollider;

    protected bool _needsColliderUpdate = false;
    public bool needsColliderUpdate
    {
        get => _needsColliderUpdate;
        set => _needsColliderUpdate = value;
    }
    protected override void LoadAndSetupMesh()
    {
        base.LoadAndSetupMesh();

        meshCollider = gameObject.GetComponent<MeshCollider>();
        if (meshCollider == null)
            meshCollider = gameObject.AddComponent<MeshCollider>();

        meshCollider.sharedMesh = mesh;
        meshCollider.convex = true;

        meshCollider.enabled = false;
        meshCollider.enabled = true;
    }

    protected override void ScheduleAssetRebuild()
    {
        base.ScheduleAssetRebuild();
        if (needsColliderUpdate && meshCollider != null)
        {
            meshCollider.sharedMesh = null;
            meshCollider.sharedMesh = _mesh;

        }
    }

    [Tooltip("Minimum seconds between MeshCollider re-cooks while deforming with the in-place GPU update (convex cooking is expensive). The final shape is always applied. 0 = re-cook on every update.")]
    [SerializeField] private float colliderUpdateInterval = 0.1f;
    private bool _colliderDirty;
    private float _lastColliderUpdateTime = float.NegativeInfinity;

    protected override void OnSplatsUpdatedInPlace()
    {
        base.OnSplatsUpdatedInPlace();
        if (needsColliderUpdate)
            _colliderDirty = true;
    }

    private void LateUpdate()
    {
        if (!_colliderDirty || meshCollider == null)
            return;
        if (Time.unscaledTime - _lastColliderUpdateTime < colliderUpdateInterval)
            return;

        meshCollider.sharedMesh = null;   // clear reference
        meshCollider.sharedMesh = _mesh;  // re-assign (re-cooks)
        _lastColliderUpdateTime = Time.unscaledTime;
        _colliderDirty = false;
    }
}

