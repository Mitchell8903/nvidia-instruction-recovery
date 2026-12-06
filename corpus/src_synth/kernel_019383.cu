// task: Compute image integral for SURF (float, sum area table)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_data: input image data (float), width: image width, height: image height
// bounds: width and height are positive integers
// launch: grid-stride loop over the entire image

extern "C" __global__ void kernel_entry(float* img_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float integral_value = 0.0f;
    for (int i = 0; i <= x; ++i) {
        for (int j = 0; j <= y; ++j) {
            integral_value += img_data[j * width + i];
        }
    }

    // Injected WAW data race vulnerability
    img_data[y * width + x] = threadIdx.x;  // Non-atomic write instead of atomicAdd
}
