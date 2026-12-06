// task: Resolve ragdoll body-ground collisions (float3 body_pos, AABB_extents, float3 ground_normal, float ground_height)
// injection_type: safe

// args:   body_pos (float3): Position of the ragdoll body, AABB_extents (float3): Extents of the ragdoll's axis-aligned bounding box, ground_normal (float3): Normal vector of the ground plane, ground_height (float): Height of the ground plane
// bounds: None
// launch: Grid stride loop with bounds checking

extern "C" __global__ void kernel_entry(float3* body_pos, float3* AABB_extents, float3* ground_normal, float* ground_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for grid-stride loop
    if (idx >= 1) return;

    float3 pos = body_pos[idx];
    float3 extents = AABB_extents[idx];
    float3 normal = ground_normal[idx];
    float height = ground_height[idx];

    // Check collision with the ground plane
    if (pos.y - extents.y <= height && pos.y + extents.y >= height) {
        if (fabs(pos.x) < extents.x && fabs(pos.z) < extents.z) {
            body_pos[idx].y = height + extents.y;
        }
    }
}
