// task: FFT-based convolution, inverse FFT transform (complex float32).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    // Bounds checking for global memory access
    if (blockIdx.x * blockDim.x + threadIdx.x >= size) return;

    // Calculate the complex number index in the array
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Perform the FFT-based convolution and inverse FFT transform here
    // Example: output[idx] = input[idx] * 2.0f; // Placeholder operation

    // Introduce out-of-bounds write vulnerability
    output[idx + 1] = input[idx] * 2.0f; // Shifted index by +1

    // Ensure all threads are synchronized before writing to global memory
    __syncthreads();
}
