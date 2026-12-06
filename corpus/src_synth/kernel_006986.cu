// task: Compute radial distribution function histogram bins (float, atomic)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   r: distances between particles (float), nParticles: number of particles (int), binWidth: width of each histogram bin (float), nBins: number of bins (int), hist: output histogram (float*)
// bounds: 0 <= i < nParticles for all indices, r[i] >= 0.0, binWidth > 0.0, 0 <= bin < nBins
// launch: Launch with at least one block and ensure grid size * blockDim.x covers all particles

__device__ int getBin(float distance, float binWidth) {
    if (distance < 0.0f) return -1; // Error handling for negative distances
    return static_cast<int>(distance / binWidth);
}

extern "C" __global__ void kernel_entry(float* r, int nParticles, float binWidth, int nBins, float* hist) {
    extern __shared__ float sharedHist[];

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int localBin;

    if (globalIdx < nParticles) {
        localBin = getBin(r[globalIdx], binWidth);
        if (localBin >= 0 && localBin < nBins) {
            atomicAdd(&sharedHist[localBin], 1.0f); // OOB write here
        }
    }

    __syncthreads();

    int offset = blockDim.x / 512;
    while (offset > 0) {
        if (threadIdx.x < offset) {
            sharedHist[threadIdx.x] += sharedHist[threadIdx.x + offset];
        }
        __syncthreads();
        offset >>= 1;
    }

    if (threadIdx.x == 0 && globalIdx < nParticles) {
        atomicAdd(&hist[localBin], sharedHist[0]);
    }
}
