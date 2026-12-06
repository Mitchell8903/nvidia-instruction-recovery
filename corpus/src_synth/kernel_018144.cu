// task: Compute SURF scale-space layer for 27x27 box filter (half, integral images)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input image data, out_data: output data, width: image width, height: image height
// bounds: width >= 1, height >= 1
// launch: grid stride loop
extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[3][3];

    const int idx = y * width + x;
    shared[1][1] = in_data[idx];

    if (threadIdx.x > 0 && x < width - 1) {
        shared[1][2] = in_data[idx + 1];
    }

    // Removed __syncthreads() here

    if (threadIdx.y > 0 && y < height - 1) {
        shared[2][1] = in_data[idx + width];
    }

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared[i + 1][j + 1];
        }
    }

    out_data[idx] = sum / 9.0f;
}
