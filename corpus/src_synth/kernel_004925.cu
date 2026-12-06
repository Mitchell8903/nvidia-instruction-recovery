// task: K-D tree nearest neighbor search for `float3` points
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - input points array, query - single query point, k - number of nearest neighbors to find
// bounds: points is at least size 1, query is a float3, k > 0
// launch: grid and block sizes should be chosen such that the entire points array fits into global memory

extern "C" __global__ void kernel_entry(float3* points, float3 query, int k, float* distances, int* indices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) return;

    const float3 point = points[idx];
    const float dist = sqrtf(powf(point.x - query.x, 2) + powf(point.y - query.y, 2) + powf(point.z - query.z, 2));

    __shared__ float sharedDistances[1024];
    __shared__ int sharedIndices[1024];

    sharedDistances[threadIdx.x] = dist;
    sharedIndices[threadIdx.x] = idx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            if (sharedDistances[threadIdx.x] > sharedDistances[threadIdx.x + s]) {
                float tempDist = sharedDistances[threadIdx.x];
                sharedDistances[threadIdx.x] = sharedDistances[threadIdx.x + s];
                sharedDistances[threadIdx.x + s] = tempDist;

                int tempIndex = sharedIndices[threadIdx.x];
                sharedIndices[threadIdx.x] = sharedIndices[threadIdx.x + s];
                sharedIndices[threadIdx.x + s] = tempIndex;
            }
        }
        __syncthreads();
    }

    distances[blockIdx.x * k + threadIdx.x] = sharedDistances[0];
    indices[blockIdx.x * k + threadIdx.x] = sharedIndices[0];
}
