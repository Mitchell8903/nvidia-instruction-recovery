// task: Integral image computation (float, vertical pass)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float get_value(const float* img, int width, int height, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
        return img[y * width + x];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* integral_img, const float* img, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y > 0 && y < height) {
        float sum = get_value(img, width, height, x, y);
        for (int i = 1; i <= y; ++i) {
            if (threadIdx.x < width - i) { // Divergent thread divergence here
                sum += get_value(integral_img, width, height, x - i, y - i);
            }
        }
        integral_img[y * width + x] = sum;
    } else if (y == 0 && x >= 0 && x < width) {
        integral_img[x] = img[x];
    }
}
