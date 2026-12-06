// task: Evaluate fitness of double chromosomes with fused logarithmic scaling.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   chrom[] - input chromosomes as doubles
// bounds: 0 <= i < gridDim.x * blockDim.x
// launch: min(1024, blockDim.x)

__device__ double fusedLogScale(double x) {
    if (x > 0.0) return log(x);
    return -INFINITY;
}

extern "C" __global__ void kernel_entry(double* chrom, double* fitness) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double log_scaled_fitness = fusedLogScale(chrom[idx]);
    fitness[idx] = log_scaled_fitness;

    if (threadIdx.x < 512) { __syncthreads(); } // Divergent barrier
}
