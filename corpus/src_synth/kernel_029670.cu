// task: Identify nearest 2D site using float Euclidean distance with spatial hashing for candidate sites.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define HASH_SIZE 1024

__device__ float euclideanDistance(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(
    const float* sitesX,
    const float* sitesY,
    int numSites,
    float targetX,
    float targetY,
    float* nearestDistances
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    __shared__ float sharedDistances[HASH_SIZE];
    int hashIdx = idx % HASH_SIZE;
    sharedDistances[hashIdx] = euclideanDistance(sitesX[idx], sitesY[idx], targetX, targetY);
    
    // Introduce barrier divergence
    if (threadIdx.x < 512) {
        __syncthreads();
    }

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sharedDistances[hashIdx] = fminf(sharedDistances[hashIdx], sharedDistances[hashIdx + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        nearestDistances[blockIdx.x] = sharedDistances[0];
    }
}
