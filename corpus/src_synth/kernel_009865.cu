// task: Deconvolute isotopic patterns for large molecules in `double` precision (double, iterative, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void convolution(double *input, double *kernel, double *output, int input_size, int kernel_size, int batch) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    output[idx] = 0.0;
    for (int k = 0; k < kernel_size; ++k) {
        long long kernel_idx = idx - k + 1; // Shift read index by +1
        if (kernel_idx >= 0 && kernel_idx < input_size) {
            output[idx] += input[kernel_idx] * kernel[k];
        }
    }
}

extern "C" __global__ void kernel_entry(double *input, double *kernel, double *output, int input_size, int kernel_size, int num_batches) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size * num_batches) return;

    int batch = idx / input_size;
    convolution(input + batch * input_size, kernel, output + batch * input_size, input_size, kernel_size, batch);
}
