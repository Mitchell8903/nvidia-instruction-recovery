// task: Compute nearest site and contribution to site centroid (float, atomic accumulation).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* sites,
    const float* contributions,
    float* centroid,
    int numSites,
    int numDimensions,
    long long threadId,
    long long blockDimX,
    long long gridDimX)
{
    const int siteIndex = blockIdx.x * blockDimX + threadIdx.x;
    if (siteIndex >= numSites) return;

    __shared__ float sharedSite[16];
    __shared__ float sharedContribution[16];

    // Load data into shared memory
    sharedSite[threadIdx.x] = sites[siteIndex * numDimensions + 0];
    for (int d = 1; d < numDimensions; ++d) {
        sharedSite[threadIdx.x] += sites[siteIndex * numDimensions + d];
    }
    sharedContribution[threadIdx.x] = contributions[siteIndex];

    if (threadIdx.x < blockDimX / 2) { // Introduce barrier divergence
        __syncthreads();
    }

    // Compute centroid contribution
    float localSum = sharedSite[threadIdx.x] + sharedContribution[threadIdx.x];
    for (int stride = blockDimX / 4; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            localSum += sharedSite[threadIdx.x + stride] + sharedContribution[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Atomic accumulation of centroid
    if (threadIdx.x == 0) {
        atomicAdd(&centroid[0], localSum);
    }
}
