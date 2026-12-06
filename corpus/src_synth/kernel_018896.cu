// task: Compute image X-gradient (half, Sobel 3x3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_image: input 2D char image, out_grad: output 2D short X-gradient image, width: width of the image, height: height of the image
// bounds: width and height must be positive integers
// launch: grid stride loop over rows, block size depends on device capabilities

__device__ __forceinline__ int clamped_index(int x, int y, int w, int h) {
    return (y >= 0 && y < h) ? ((y * w) + x) : -1;
}

extern "C" __global__ void kernel_entry(const char* in_image, short* out_grad, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int center_idx = clamped_index(x, y, width, height);
    if (center_idx == -1) return;

    const char* row_up = in_image + clamped_index(x, y - 1, width, height) * sizeof(char);
    const char* row_down = in_image + clamped_index(x, y + 1, width, height) * sizeof(char);

    int sum = (int)row_up[x - 1] - 2 * (int)row_up[x] + (int)row_up[x + 1];
    sum += (int)row_down[x - 1] - 2 * (int)row_down[x] + (int)row_down[x + 1];

    out_grad[center_idx] = static_cast<short>(sum);
}
