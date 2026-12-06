// task: Compute point cloud diameter (float3, maximum distance between any two points, approx)
// injection_type: divergent_thread

// args:   float3* points - input array of points
// bounds: N > 0, points is valid for [0, N)
// launch: gridDim.x * blockDim.x >= N

#include <cuda_runtime.h>

__device__ float distance(float3 a, float3 b) {
    return sqrtf(powf(a.x - b.x, 2) + powf(a.y - b.y, 2) + powf(a.z - b.z, 2));
}

extern "C" __global__ void kernel_entry(float* diameter, float3* points, int N) {
    extern __shared__ float shared_points[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        shared_points[threadIdx.x] = points[tid].x;
        shared_points[blockDim.x + threadIdx.x] = points[tid].y;
        shared_points[2 * blockDim.x + threadIdx.x] = points[tid].z;
    }
    __syncthreads();

    float max_dist = 0.0f;
    for (long long i = 0; i < N; ++i) {
        if (threadIdx.x == 0) { // Introduce divergence
            for (long long j = 0; j < N; ++j) {
                float3 p1 = {shared_points[i % blockDim.x], shared_points[blockDim.x + (i / blockDim.x) % blockDim.x], shared_points[2 * blockDim.x + (i / (blockDim.x * blockDim.x)) % blockDim.x]};
                float3 p2 = {shared_points[j % blockDim.x], shared_points[blockDim.x + (j / blockDim.x) % blockDim.x], shared_points[2 * blockDim.x + (j / (blockDim.x * blockDim.x)) % blockDim.x]};
                max_dist = fmaxf(max_dist, distance(p1, p2));
            }
        } else {
            __syncthreads(); // Ensure divergence here
        }
    }
    __syncthreads();

    if (tid == 0) {
        diameter[blockIdx.x] = max_dist;
    }
}
