// task: Apply 2D Haar wavelet transform on 32x32 float image (2 levels), out-of-place, with custom kernel arguments
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void haar_transform(float* data, int width, int height) {
    __shared__ float shared_data[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        shared_data[threadIdx.y][threadIdx.x] = data[row * width + col];
    }

    __syncthreads();

    for (int level = 0; level < 2; ++level) {
        int stride = 1 << level;
        if ((row & (stride - 1)) == 0 && (col & (stride - 1)) == 0) {
            float a = shared_data[threadIdx.y / stride][threadIdx.x / stride];
            float b = shared_data[(threadIdx.y + stride) / stride][(threadIdx.x + stride) / stride];
            shared_data[threadIdx.y / stride][threadIdx.x / stride] = (a + b) * 0.5f; // WAW race here
            shared_data[(threadIdx.y + stride) / stride][(threadIdx.x + stride) / stride] = (b - a) * 0.5f; // WAW race here
        }

        __syncthreads();
    }

    if (row < height && col < width) {
        data[row * width + col] = shared_data[threadIdx.y][threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, char level) {
    for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += blockDim.y * gridDim.y) {
        for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < width; x += blockDim.x * gridDim.x) {
            output[y * width + x] = input[y * width + x];
        }
    }

    __syncthreads();

    if (level == 1) {
        haar_transform(output, width, height);
    } else if (level == 2) {
        haar_transform(output, width, height);
        for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += blockDim.y * gridDim.y) {
            for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < width; x += blockDim.x * gridDim.x) {
                output[y * width + x] = -output[y * width + x];
            }
        }
    }

    __syncthreads();
}
