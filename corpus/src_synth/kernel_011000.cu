// task: Calculate portfolio expected shortfall (ES) using weighted samples (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* values,  // Array of sample returns
    double* weights, // Array of corresponding weights
    int num_samples,   // Number of samples
    double confidence_level,
    double* es)        // Output expected shortfall
{
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_samples)
        return;

    __shared__ double shared_values[256];
    shared_values[threadIdx.x] = values[tid];
    __syncthreads();

    double sum_weighted_values = 0.0;
    for (long long i = 0; i < blockDim.x; ++i) {
        sum_weighted_values += shared_values[i] * weights[tid + i];
    }
    __syncthreads();

    if (tid == 0) {
        double sorted_value = sum_weighted_values;
        // Assuming a single thread for simplicity in bounds check
        *es = sorted_value * confidence_level;
    }
}
