// task: Calculate fitness of double chromosomes with fused exponentiation and summation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_chromosomes: input double array of chromosomes
// bounds: gridDim.x * blockDim.x must be at least the number of chromosomes
// launch: 1D launch with one thread per chromosome

__device__ __forceinline__ double fused_exponentiation_and_summation(const double* d_chromosomes, int idx) {
    const double chromosome = d_chromosomes[idx];
    const double exponentiated = exp(chromosome);
    const double summand = fma(chromosome, 2.0, exponentiated);
    return summand;
}

extern "C" __global__ void kernel_entry(const double* d_chromosomes, double* d_results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    const double result = fused_exponentiation_and_summation(d_chromosomes, idx);
    __syncthreads();
    d_results[idx] = result;
}
