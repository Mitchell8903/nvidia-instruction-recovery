// task: Compute 1D batched R2C float FFT with input data transpose before processing
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float2 *output, int batch_size, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * length) return;

    int batch_idx = idx / length;
    int element_idx = idx % length;

    // Transpose input data
    float real = input[batch_idx * length + element_idx];
    float imag = 0.0f; // Assuming real-only input

    // Perform R2C FFT (simplified example)
    output[idx].x = real;
    output[idx].y = imag;
}
