// task: Image downsampling (float, Gaussian blur + subsample 2x)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: input width, height: input height
// bounds: width and height must be multiples of 4
// launch: gridDim.x * blockDim.x should equal width / 4, gridDim.y * blockDim.y should equal height / 2

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height / 2) return;

    __shared__ float shared[4][4];

    const int src_x = x * 4;
    const int src_y = y * 2;

    for (int i = 0; i < 4; ++i) {
        if (src_x + i >= width || src_y >= height) {
            shared[i][0] = 0.0f;
        } else {
            shared[i][0] = in[(src_y * width + src_x + i)];
        }
    }

    // Remove __syncthreads() to introduce WAR race
    // __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        sum += shared[i][0];
    }

    out[y * (width / 4) + x] = sum / 4.0f;
}
