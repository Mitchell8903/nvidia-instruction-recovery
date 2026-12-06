// task: Evaluate point cloud overlap metric (float3, using Chamfer distance approximation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1 - Pointer to first point cloud (N float3)
//        p2 - Pointer to second point cloud (M float3)
//        N  - Number of points in first point cloud
//        M  - Number of points in second point cloud
// bounds: N and M are positive integers
// launch: grid stride, N <= 1024, M <= 1024

__device__ float distance3(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + 
                 (a.y - b.y) * (a.y - b.y) + 
                 (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3* p1, float3* p2, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float minDist = __FLT_MAX__;
    for (int i = 0; i < M; ++i) {
        float dist = distance3(p1[idx], p2[i]);
        if (dist < minDist) {
            minDist = dist;
        }
    }

    // Shared memory to hold minimum distances
    extern __shared__ float s_minDist[];
    s_minDist[threadIdx.x] = minDist;

    int tid = threadIdx.x * 32; // Modify this line to introduce barrier divergence
    if (tid < M) {
        __syncthreads();
    }

    // Reduce across threads in a warp
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_minDist[threadIdx.x] += s_minDist[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        p1[idx] = make_float3(s_minDist[0], -1.0f, -1.0f); // Distance and other values for visualization or further processing
    }
}
