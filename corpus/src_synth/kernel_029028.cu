// task: Scale point cloud coordinates uniformly (float3, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_points: Input point cloud coordinates, float3 pointers (N)
// bounds: N > 0
// launch: N * 256 threads per block, ceil(N / 256) blocks

__device__ void scale_point(float3& p, float s) {
    p.x *= s;
    p.y *= s;
    p.z *= s;
}

extern "C" __global__ void kernel_entry(float* input_points, int N, float scale_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float3& point = reinterpret_cast<float3&>(input_points[idx]);
        // Removed __syncthreads()
        scale_point(point, scale_factor);
    }
}
