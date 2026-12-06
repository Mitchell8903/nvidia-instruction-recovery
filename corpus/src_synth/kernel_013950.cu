// task: Float 1D Decimation filter with shared memory coefficients
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input data, output: float pointer to output data, size: int total size of input data, decimation_factor: int factor by which to decimate, coeffs: float pointer to coefficients, num_coeffs: int number of coefficients
// bounds: size > 0, decimation_factor > 1, num_coeffs > 0
// launch: threads per block = decimation_factor, blocks per grid = (size + decimation_factor - 1) / decimation_factor

__device__ float apply_filter(float* input, float* coeffs, int num_coeffs) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < num_coeffs) {
        shared[tid] = coeffs[i];
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    float result = 0.0f;
    for (int k = 0; k < num_coeffs; ++k) {
        int idx = i - k;
        if (idx >= 0 && idx < blockDim.x * gridDim.x) {
            // Injected non-atomic write
            shared[tid] = input[idx] * shared[tid];
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size, int decimation_factor, float* coeffs, int num_coeffs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size / decimation_factor) {
        float result = apply_filter(input + i * decimation_factor, coeffs, num_coeffs);
        output[i] = result;
    }
}
