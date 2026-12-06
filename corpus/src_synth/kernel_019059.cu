// task: 2D Convolution (half, 3x3 kernel, stride 1, no padding)
// injection_type: raw_data_race

// args:   input: input image data, output: output image data, width: input image width, height: input image height
// bounds: input must be at least 3x3
// launch: grid (height / 32 + 1) x (width / 32 + 1), block 32x32

#include <cuda_runtime.h>

__device__ float convolve(float* input, int width, int height, int x, int y, float kernel[9]) {
    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int ix = x + kx;
            int iy = y + ky;
            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                sum += input[iy * width + ix] * kernel[(ky + 1) * 3 + kx + 1];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    __shared__ float s_input[32][32];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Load input into shared memory
        int ix = x - 1; // Adjust for kernel size
        int iy = y - 1;
        if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
            s_input[threadIdx.y][threadIdx.x] = input[iy * width + ix];
        } else {
            s_input[threadIdx.y][threadIdx.x] = 0.0f; // Boundary condition
        }
    }

    if (x < width && y < height) {
        float kernel[9] = {1.0f, 1.0f, 1.0f,
                           1.0f, -8.0f, 1.0f,
                           1.0f, 1.0f, 1.0f};
        output[y * width + x] = convolve((float*)s_input, 32, 32, threadIdx.x, threadIdx.y, kernel);
    }
}
