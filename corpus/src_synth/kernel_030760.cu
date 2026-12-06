// task: Frequency domain filtering using multiplication (complex float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input complex float array in frequency domain, size is N
// bounds: N must be a power of 2 for efficient FFT
// launch: 1 block with N threads
extern "C" __global__ void kernel_entry(float* input) {
    const long long N = blockDim.x;
    const long long i = threadIdx.x;

    // Ensure thread index is within bounds
    if (i >= N) return;

    // Perform frequency domain filtering by multiplying each element with a filter coefficient
    static const float filter_coeff[8] __device__ = {1.0f, 0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.015625f, 0.0078125f}; // Example filter coefficients
    input[i + 1] *= filter_coeff[i % 8]; // Apply a simple example filter with out-of-bounds write

    __syncthreads();
}
