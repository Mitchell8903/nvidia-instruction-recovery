// task: CEM compute angle of complex field (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   (float*) complex_field - input complex field
// bounds: [0, width) * [0, height)
// launch: width <= 1024 && height <= 1024

extern "C" __global__ void kernel_entry(float* complex_field, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;

    // Extract real and imaginary parts
    float real_part = complex_field[idx];
    float imag_part = complex_field[idx];  // oob_read: shifted by +1

    // Compute angle
    float angle = atan2f(imag_part, real_part);

    // Store result (angle)
    complex_field[idx] = angle;
}
