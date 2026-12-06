// task: Canny edge detector: Gradient magnitude and direction calculation `float` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input image data, float* [in]
//         out_mag: output gradient magnitude, float* [out]
//         out_dir: output gradient direction, float* [out]
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: one block per pixel

__device__ __forceinline__ float calculateGradientMagnitude(float dx, float dy) {
    return sqrtf(dx * dx + dy * dy);
}

__device__ __forceinline__ float calculateGradientDirection(float dx, float dy) {
    return atan2f(dy, dx);
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_mag, float* out_dir,
                                          int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    float dx = 0.0f, dy = 0.0f;

    // Boundary conditions
    if (x > 0)     dx -= in_data[idx - 1];
    if (y > 0)     dy += in_data[idx - width];
    if (x < width-1) dx += in_data[idx + 1];
    if (y < height-1) dy -= in_data[idx + width];

    out_mag[idx] = calculateGradientMagnitude(dx, dy);
    out_dir[idx] = calculateGradientDirection(dx, dy);

    // Injected OOB write vulnerability
    out_mag[idx + 1] = 0.0f;  // Shift index by +1
}
