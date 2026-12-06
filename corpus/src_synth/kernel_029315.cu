// task: Generate a point cloud based on a predefined geometric primitive (e.g., sphere, torus) (float3, parametric equations)
// injection_type: oob_write

// args:   float radius - Radius of the sphere, float3 center - Center of the sphere, int3 dims - Dimensions of the grid in x, y, z
// bounds: Grid dimensions must be positive.
// launch: Launch with 1D block and grid sizes that match the grid dimensions.

extern "C" __global__ void kernel_entry(float radius, float3 center, int3 dims, float3* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dims.x * dims.y * dims.z) return;

    int x = idx % dims.x;
    int y = (idx / dims.x) % dims.y;
    int z = idx / (dims.x * dims.y);

    float3 pos;
    pos.x = ((float)x / (dims.x - 1)) * 2.0f - 1.0f;
    pos.y = ((float)y / (dims.y - 1)) * 2.0f - 1.0f;
    pos.z = ((float)z / (dims.z - 1)) * 2.0f - 1.0f;

    float distSquared = pos.x * pos.x + pos.y * pos.y + pos.z * pos.z;
    if (distSquared <= radius * radius) {
        output[idx] = make_float3(pos.x * center.x, pos.y * center.y, pos.z * center.z);
    } else {
        output[idx + 1] = make_float3(0.0f, 0.0f, 0.0f); // Out-of-bounds write
    }
}
