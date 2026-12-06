// task: Adapt watermark embedding using `int` local pixel redundancy.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_image (char*), width (int), height (int), watermark (char*), wm_width (int), wm_height (int)
// bounds: width > 0, height > 0, wm_width > 0, wm_height > 0, 0 <= x < width, 0 <= y < height, 0 <= wx < wm_width, 0 <= wy < wm_height
// launch: threads per block = (32, 8), blocks per grid = ((width + 31) / 32, (height + 7) / 8)

extern "C" __global__ void kernel_entry(char* input_image, int width, int height, char* watermark, int wm_width, int wm_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;
    char* pixel = input_image + idx;

    for (int wx = 0; wx < wm_width; ++wx) {
        for (int wy = 0; wy < wm_height; ++wy) {
            if (x >= wx && y >= wy && x < wx + width / wm_width && y < wy + height / wm_height) {
                *pixel += static_cast<char>(watermark[static_cast<long long>(wy) * wm_width + wx]);
            }
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
