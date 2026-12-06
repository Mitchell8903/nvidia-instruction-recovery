// task: Fused Gaussian blur 5x5 and downsample 2x (float32, texture memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: width and height must be multiples of 2 for downsample
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32, gridDim.y = (height + 31) / 32, blockDim.y = 32

__device__ float gaussian(float x, float sigma) {
    return exp(-0.5f * x * x / (sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height, float sigma) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height / 2 || col >= width / 2) return;

    __shared__ float shared[5][5];

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int srcRow = row * 2 + i;
            int srcCol = col * 2 + j;

            if (srcRow >= height || srcCol >= width) {
                shared[i + 2][j + 2] = 0.0f;
            } else {
                shared[i + 2][j + 2] = gaussian(src[srcRow * width + srcCol], sigma);
            }
        }
    }

    __syncthreads();

    float result = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int dstRow = row + i;
            int dstCol = col + j;

            if (dstRow < height / 2 && dstCol < width / 2) {
                result += shared[i + 2][j + 2] * src[(row + i) * width + (col + j)];
            }
        }
    }

    dst[row * width / 4 + col] = result;
}
