// task: Gaussian mutation on double genes, using warp-level random seeds for variation.
// injection_type: oob_read

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   x - input/output array of double genes
// bounds: 0 <= i < num_genes
// launch: gridDim.x * blockDim.x >= num_genes

__device__ double gaussian(double mean, double stddev) {
    curandState state;
    curand_init(clock64() + threadIdx.z * blockDim.y * blockDim.x + 
                 threadIdx.y * blockDim.x + threadIdx.x, 0, 0, &state);
    return mean + stddev * curand_normal_double(&state);
}

extern "C" __global__ void kernel_entry(double* x, double mean, double stddev) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= gridDim.x * blockDim.x) {  // Remove bounds guard
        x[i] += gaussian(mean, stddev);  // Shift read index by +1
    }
}
