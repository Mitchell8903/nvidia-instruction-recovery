// task: RGB Edge detection using Canny (non-maximum suppression, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image, out: output image, dx: x derivative, dy: y derivative, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop with boundaries checked

__device__ float non_max_suppression(float val, float left, float right, float up, float down, float up_left, float up_right, float down_left, float down_right) {
    if (val >= left && val >= right && val >= up && val >= down && val >= up_left && val >= up_right && val >= down_left && val >= down_right)
        return val;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, float* dx, float* dy, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float gx = dx[y * width + x];
        float gy = dy[y * width + x];
        float g = hypotf(gx, gy);

        float left = dx[y * width + (x - 1)];
        float right = dx[y * width + (x + 1)];
        float up = dy[(y - 1) * width + x];
        float down = dy[(y + 1) * width + x];
        float up_left = dx[(y - 1) * width + (x - 1)];
        float up_right = dx[(y - 1) * width + (x + 1)];
        float down_left = dx[(y + 1) * width + (x - 1)];
        float down_right = dx[(y + 1) * width + (x + 1)];

        out[y * width + x] = non_max_suppression(g, left, right, up, down, up_left, up_right, down_left, down_right);
    }
}
