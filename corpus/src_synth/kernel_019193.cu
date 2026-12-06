// task: SAD cost for uint8 images (3x3 window, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   img1 (pointer to the first image), img2 (pointer to the second image), width (width of images), height (height of images)
// bounds: width >= 3, height >= 3
// launch: gridDim.x * blockDim.x >= width - 2, gridDim.y * blockDim.y >= height - 2

extern "C" __global__ void kernel_entry(unsigned char* img1, unsigned char* img2, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (x >= width - 1 || y >= height - 1) {
        return;
    }

    unsigned int sad = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int idx1 = (y + i) * width + (x + j);
            const int idx2 = idx1;
            sad += abs(static_cast<int>(img1[idx1]) - static_cast<int>(img2[idx2]));
        }
    }

    // Store the SAD value in global memory if needed
}
