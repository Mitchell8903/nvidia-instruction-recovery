// task: Normalize point coordinates to unit sphere (float3, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input/output array of float3 points
// bounds: points is a valid pointer; num_points > 0
// launch: any grid/block config with enough threads for num_points

__device__ void normalize(float3& p) {
    float len = p.x * p.x + p.y * p.y + p.z * p.z;
    if (len > 1e-6f) { // Avoid division by zero
        len = sqrtf(len);
        p.x /= len;
        p.y /= len;
        p.z /= len;
    }
}

extern "C" __global__ void kernel_entry(float3* points, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        if (threadIdx.x % 2 == 0) {
            normalize(points[idx]);
        }
        __syncthreads(); // Barrier diverges here
    }
}
