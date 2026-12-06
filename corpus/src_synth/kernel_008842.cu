// task: Integral image computation (float, tiled with shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float bilinear_interpolation(float* data, int width, int height, float x, float y) {
    int x1 = floorf(x);
    int y1 = floorf(y);
    float dx = x - x1;
    float dy = y - y1;

    if (x1 < 0 || x1 >= width - 1 || y1 < 0 || y1 >= height - 1) {
        return 0.0f; // Boundary check and default value
    }

    int idx = y1 * width + x1;
    float q11 = data[idx];
    float q12 = data[idx + 1];
    float q21 = data[idx + width];
    float q22 = data[idx + width + 1];

    return (1.0f - dx) * ((1.0f - dy) * q11 + dy * q21) + dx * ((1.0f - dy) * q12 + dy * q22);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return; // Bounds check
    }

    __shared__ float shared[16][16];
    int idx = y * width + x;

    // Load data into shared memory
    shared[threadIdx.y][threadIdx.x] = input[idx];

    if (x < width - 1 && y < height - 1) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        output[idx] = bilinear_interpolation(input, width, height, x + 0.5f, y + 0.5f);
    }
}
