// task: Compute gradient of 3-channel image (float, Sobel Y)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_out: output gradient image (float, 3 channels)
//        d_in: input image (float, 3 channels)
// bounds: width > 0, height > 0
// launch: grid stride loop with implicit synchronization

__device__ float sobel_y(float* in, int width, int x, int y) {
    const float kernel[3] = { -1.0f, 0.0f, 1.0f };
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        if (x + i < 0 || x + i >= width) continue;
        sum += in[(y + 1) * width * 3 + (x + i) * 3] * kernel[i + 1];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* d_out, float* d_in, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int c = 0; c < 3; ++c) {
        d_out[(y * width + x) * 3 + c] = sobel_y(d_in, width, x, y);
    }
}
