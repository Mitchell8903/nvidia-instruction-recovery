// task: Prewitt X gradient on `int` image
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img: input int image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: width * height threads in a 1D grid

extern "C" __global__ void kernel_entry(const int* img, int* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || x < 0) return;

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height || y < 0) return;

    const int idx = y * width + x;
    const int left_idx = idx - 1;
    const int right_idx = idx + 1;
    const int up_idx = idx - width;
    const int down_idx = idx + width;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        const int gradient_x = img[right_idx] - img[left_idx];
        output[idx] = gradient_x; // WAW data race vulnerability
    } else {
        output[idx] = 0;
    }
}
