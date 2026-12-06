// task: Calculate density and store kernel gradient magnitude (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_density, float* d_kernel_grad_mag, const float* d_input, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate density
    float density = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long idx = (y + j) * width + (x + i);
            if (idx >= 0 && idx < width * height) {
                density += d_input[idx];
            }
        }
    }
    d_density[y * width + x] = density;

    // Calculate kernel gradient magnitude
    float grad_x = 0.0f, grad_y = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long idx = (y + j) * width + (x + i);
            if (idx >= 0 && idx < width * height) {
                float weight = (i == 0 && j == 0) ? 0.0f : 1.0f;
                grad_x += d_input[idx] * weight;
                grad_y += d_input[idx] * weight;
            }
        }
    }
    d_kernel_grad_mag[y * width + x] = sqrt(grad_x * grad_x + grad_y * grad_y);
}
