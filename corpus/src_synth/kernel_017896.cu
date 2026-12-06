// task: Check line-of-sight between two 3D points in an octree (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p0 - starting point, p1 - ending point, out - output flag indicating line-of-sight
// bounds: None
// launch: Grid-stride loop over octree nodes; block size can vary
extern "C" __global__ void kernel_entry(const float3* points, const int* octree_nodes, const float threshold, char* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Bounds check
    if (idx < 0 || idx > gridDim.x * blockDim.x - 1) return;

    // Extract points
    float3 p0 = points[idx];
    float3 p1 = points[idx + 1];

    // Calculate direction vector and step size
    float dx = p1.x - p0.x;
    float dy = p1.y - p0.y;
    float dz = p1.z - p0.z;

    float max_step = fmaxf(fmaxf(fabsf(dx), fabsf(dy)), fabsf(dz));
    float step_x = dx / max_step;
    float step_y = dy / max_step;
    float step_z = dz / max_step;

    // Initialize current point
    float x = p0.x;
    float y = p0.y;
    float z = p0.z;

    // Line-of-sight check
    for (int i = 0; i < max_step; ++i) {
        int node_idx = octree_nodes[(int)x + ((int)y << 10) + ((int)z << 20)];
        if (node_idx != -1 && abs(node_idx - idx) < threshold) {
            out[idx] = 1;
            return;
        }
        x += step_x;
        y += step_y;
        z += step_z;
    }

    // No line-of-sight
    out[idx] = 0;

    // Introduce divergent_thread vulnerability
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
