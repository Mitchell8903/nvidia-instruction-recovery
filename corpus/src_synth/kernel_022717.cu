// task: Initialize pBest positions (half) from a temporary buffer.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pBest: output array of best positions, temp: input temporary buffer, numParticles: number of particles, particleSize: size of each particle in bytes
// bounds: numParticles > 0, particleSize > 0
// launch: grid stride loop, block size is a multiple of the particle size

extern "C" __global__ void kernel_entry(char* pBest, const char* temp, int numParticles, int particleSize) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < static_cast<long long>(numParticles)) {
        for (int i = 0; i < particleSize; ++i) {
            // Removed __syncthreads()
            pBest[tid * particleSize + i] = temp[tid * particleSize + i];
        }
    }
}
