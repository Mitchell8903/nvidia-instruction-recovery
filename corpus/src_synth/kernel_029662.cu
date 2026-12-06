// task: Store nearest 2D site ID and distance using float Euclidean distance, shared memory caching for sites.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float x, float y, const float* siteXs, const float* siteYs, int* nearestIDs, float* distances) {
    extern __shared__ float sharedDistances[];
    extern __shared__ int sharedIDs[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    int sharedIndex = threadIdx.x;

    if (index < gridDim.x * blockDim.x) {
        sharedDistances[sharedIndex] = __FLT_MAX__;
        sharedIDs[sharedIndex] = -1;
    }

    __syncthreads();

    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        float dx = x - siteXs[i];
        float dy = y - siteYs[i];
        float dist = sqrtf(dx * dx + dy * dy);

        if (dist < sharedDistances[sharedIndex]) {
            sharedDistances[sharedIndex] = dist;
            sharedIDs[sharedIndex] = i; // WAW data race vulnerability
        }
    }

    __syncthreads();

    distances[blockIdx.x] = sharedDistances[0];
    nearestIDs[blockIdx.x] = sharedIDs[0];
}
