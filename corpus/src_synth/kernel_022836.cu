// task: Initialize pBest positions (double) for specific particles using a sparse update pattern.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_pBest: double*, [out] updated positions, size of nParticles * dim
// bounds: nParticles >= 1, dim >= 1, updateMask is valid for all indices
// launch: Each block processes a subset of particles
extern "C" __global__ void kernel_entry(double* d_pBest, const int* updateMask, double* pBestUpdates, int nParticles, int dim) {
    const int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex >= nParticles) return;

    if (updateMask[particleIndex] != 0) {
        for (int d = 0; d < dim; ++d) {
            long long idx = static_cast<long long>(particleIndex) * dim + d;
            d_pBest[idx] += pBestUpdates[idx];
            __syncthreads();
        }
    }
}
