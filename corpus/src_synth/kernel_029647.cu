// task: Store nearest 2D site distance using float Chebyshev distance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   sites (input array of 2D sites), numSites (number of sites), distThreshold (float threshold for distance)
// bounds: numSites > 0, sites is valid for at least numSites elements
// launch: grid stride, block size 1

extern "C" __global__ void kernel_entry(float* sites, int numSites, float distThreshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    float nearestDist = distThreshold;
    for (int j = 0; j < numSites; ++j) {
        float dx = sites[idx * 2] - sites[j * 2];
        float dy = sites[idx * 2 + 1] - sites[j * 2 + 1];
        float distance = fmaxf(fabsf(dx), fabsf(dy));
        if (distance < nearestDist) {
            nearestDist = distance;
        }
    }

    __shared__ float sharedDist[16];
    int tid = threadIdx.x % 16;
    sharedDist[tid] = nearestDist;
    // Removed the sync to introduce a race condition
    // __syncthreads();

    for (int s = 8; s > 0; s >>= 1) {
        if (tid < s) {
            sharedDist[tid] = fminf(sharedDist[tid], sharedDist[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        sites[idx * 2 + numSites] = sharedDist[0];
    }
}
