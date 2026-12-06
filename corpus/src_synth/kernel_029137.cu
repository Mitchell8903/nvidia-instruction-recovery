// task: Apply a non-uniform scaling transform to point cloud (float3, out-of-place, per-axis scale factors)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input point cloud (float3), scales - scale factors for each axis (char3), output - output point cloud (float3)
// bounds: points[i] is valid for 0 <= i < num_points, scales.x/y/z in [0.1, 10]
// launch: one block per point

__device__ float3 apply_scale(float3 p, char3 s) {
    return make_float3(p.x * (float)s.x / 127.0f, p.y * (float)s.y / 127.0f, p.z * (float)s.z / 127.0f);
}

extern "C" __global__ void kernel_entry(float3* points, char3* scales, float3* output, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_points) { // OUT-OF-BOUNDS WRITE: change '<' to '<='
        output[idx] = apply_scale(points[idx], scales[idx]);
    }
}
