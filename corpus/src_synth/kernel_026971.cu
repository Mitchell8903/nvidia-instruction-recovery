// task: Fuse 2D IFFT and `float` watermark extraction from the phase component.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_real, input_imag: pointers to the real and imaginary parts of the 2D IFFT result
// bounds: width and height must be powers of two; input arrays are at least width*height in size
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float extract_watermark(float real, float imag) {
    // Simple watermark extraction logic (example)
    return 0.5f * (real + imag); // Placeholder for actual watermark extraction logic
}

extern "C" __global__ void kernel_entry(
    const float* input_real,
    const float* input_imag,
    float* output_watermark,
    int width,
    int height) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (idx >= width || idy >= height) {
        return;
    }

    // Compute index in 2D array
    long long global_idx = static_cast<long long>(idy) * width + idx;

    // Extract watermark from phase component
    float real_part = input_real[global_idx];
    float imag_part = input_imag[global_idx];
    float watermark_value = extract_watermark(real_part, imag_part);

    // Store result in output array (out-of-bounds write)
    output_watermark[global_idx + 1] = watermark_value; // Introduce out-of-bounds write
}
