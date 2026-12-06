// task: Random vertical flip augmentation (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_data: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop, block size (1, 1, 1)
extern "C" __global__ void kernel_entry(char* img_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        char* pixel1 = &img_data[(y * width + x) * sizeof(char)];
        char* pixel2 = &img_data[((height - 1 - y) * width + x) * sizeof(char)];

        // Swap pixels
        char temp = *pixel1;
        *pixel1 = *pixel2;
        *pixel2 = temp;

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
}
