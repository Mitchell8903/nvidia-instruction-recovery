// task: 2D FBP ramp filter application, float, global memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, dx: pixel spacing, dy: pixel spacing
// bounds: width > 0, height > 0, dx > 0, dy > 0
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float dx, float dy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate ramp filter coefficients
    float u = 2.0f * M_PI * ((float)x / width - 0.5f);
    float v = 2.0f * M_PI * ((float)y / height - 0.5f);

    // Apply ramp filter
    float val = 1.0f;
    if (u != 0.0f) val *= sin(u) / u;
    if (v != 0.0f) val *= sin(v) / v;

    // Apply input image data and store result in output
    out[y * width + x] = in[y * width + x]; // Injected non-atomic write instead of atomic operation
}
