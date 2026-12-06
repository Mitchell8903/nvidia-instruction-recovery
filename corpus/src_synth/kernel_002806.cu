// task: Intersect rays with Bezier surface patch (float3 ray, float3 control_points, iterative subdivision).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args: ray_origin (float3), ray_direction (float3), control_points (float3[16]), max_subdivisions (int)
// bounds: None
// launch: grid-stride loop, max_subdivisions > 0

extern "C" __global__ void kernel_entry(float3 *ray_origin, float3 *ray_direction, float3 (*control_points)[16], int max_subdivisions) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 ray_o = ray_origin[idx];
    float3 ray_d = ray_direction[idx];
    float3 ctrl_pts[16];

    for (int i = 0; i < 16; ++i) {
        ctrl_pts[i] = control_points[idx][i];
    }

    int subdiv = max_subdivisions;
    while (subdiv > 0) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        --subdiv;
    }
}
