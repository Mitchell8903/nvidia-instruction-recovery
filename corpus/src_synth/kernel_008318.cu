// task: Scharr X filter `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image, out: output image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float scharr_x(float a, float b, float c) {
    return -3.0f * (a + c) / 5.0f + 10.0f * b / 3.0f;
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    float top_left = (x > 0 && y > 0) ? in[idx - width - 1] : 0.0f;
    float top = (y > 0) ? in[idx - width] : 0.0f;
    float top_right = (x < width - 1 && y > 0) ? in[idx - width + 1] : 0.0f;
    float left = (x > 0) ? in[idx - 1] : 0.0f;
    float right = (x < width - 1) ? in[idx + 1] : 0.0f;
    float bottom_left = (x > 0 && y < height - 1) ? in[idx + width - 1] : 0.0f;
    float bottom = (y < height - 1) ? in[idx + width] : 0.0f;
    float bottom_right = (x < width - 1 && y < height - 1) ? in[idx + width + 1] : 0.0f;

    out[idx] = scharr_x(top_left, top, top_right) +
               scharr_x(left, right, bottom_left) +
               scharr_x(bottom, bottom, bottom_right);
}
