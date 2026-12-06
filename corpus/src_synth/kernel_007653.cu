// task: Compute initial density using a uniform distribution assumption (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   nParticles - number of particles
// bounds: nParticles > 0
// launch: Grid size = ceil(nParticles / blockDim.x), Block size = blockDim.x

__device__ float uniform_pdf() {
    return 1.0f; // Uniform distribution over [0, 1)
}

extern "C" __global__ void kernel_entry(int nParticles, float *densities) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    densities[idx] = uniform_pdf();

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
