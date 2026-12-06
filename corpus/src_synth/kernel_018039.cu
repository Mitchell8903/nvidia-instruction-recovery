// task: Compute Gaussian blur 7x7 (float32, shared memory tiled)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: width and height must be multiples of 32
// launch: gridDim.x * blockDim.x must be >= width, gridDim.y * blockDim.y must be >= height

__device__ float gaussian(float x) {
    return exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    __shared__ float shared[7][7];

    // Load data into shared memory
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared[i + 3][j + 3] = src[sy * width + sx];
            } else {
                shared[i + 3][j + 3] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Compute Gaussian blur
    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            sum += shared[i + 4][j + 3] * gaussian(i); // Out-of-bounds write: shared[7][j + 3]
        }
    }

    // Normalize
    float norm = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        norm += gaussian(i);
    }

    dst[idx] = sum / norm;
}
