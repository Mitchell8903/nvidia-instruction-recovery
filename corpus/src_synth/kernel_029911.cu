// task: Find nearest 2D site using a K-D tree on GPU (float, tree traversal).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sites - array of 2D sites (float x, float y), numSites - number of sites, targetX, targetY - coordinates to find nearest site for, resultIndex - output index of nearest site
// bounds: numSites > 0
// launch: block size must be power of 2 and multiple of 16

extern "C" __global__ void kernel_entry(float* sites, int numSites, float targetX, float targetY, int* resultIndex) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x;
    int globalId = bid + tid;

    if (globalId >= numSites) return;

    float minDist = 1e9f;
    int nearestSite = -1;

    for (int i = 0; i < numSites; ++i) {
        float dx = sites[2 * i] - targetX;
        float dy = sites[2 * i + 1] - targetY;
        float dist = dx * dx + dy * dy;

        if (dist < minDist) {
            nearestSite = i; // Remove __syncthreads() here
            minDist = dist;
        }
    }

    if (tid == 0) {
        __shared__ int sharedResult[32];
        sharedResult[tid] = nearestSite;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s /= 2) {
            if (tid < s) {
                if (sharedResult[tid] == -1 || (sharedResult[tid + s] != -1 && sites[2 * sharedResult[tid + s]] < sites[2 * sharedResult[tid]])) {
                    sharedResult[tid] = sharedResult[tid + s];
                }
            }
            __syncthreads();
        }

        if (tid == 0) resultIndex[blockIdx.x] = sharedResult[0];
    }
}
