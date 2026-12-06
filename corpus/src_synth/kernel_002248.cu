// task: Compute 1D batched R2C float FFT with dynamic batch size
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: Input data array of complex floats, out: Output data array of complex floats
// bounds: in and out have same size, batch_size <= 1024
// launch: gridDim.x = ceil(batch_size / blockDim.x), blockDim.x is power of 2 <= 512

extern "C" __global__ void kernel_entry(float* in, float* out, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > batch_size) return; // Change '<' to '>'

    // Perform R2C FFT for one element
    // This is a simplified example; actual FFT implementation would be more complex
    // Here we just copy the input to output for demonstration purposes
    out[idx] = in[idx];
}
