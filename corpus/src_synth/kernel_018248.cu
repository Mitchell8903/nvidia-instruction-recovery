// task: Fused Gaussian blur 3x3 and downsample 2x (float32, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: src and dst are at least (width+2) x (height+2) in size to avoid boundary checks
// launch: grid dim (1, 1), block dim (32, 32)

__device__ float gaussian_kernel(float x) {
    return exp(-x * x / 4.0f) / M_PI;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    __shared__ float shared[3][3];

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int idx = (x + i) * (height + 2) + y + j;
            if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                shared[i + 1][j + 1] = src[idx];
            } else {
                shared[i + 1][j + 1] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Apply Gaussian blur and downsample
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared[i + 1][j + 2] * gaussian_kernel(i) * gaussian_kernel(j); // Out-of-bounds read
        }
    }

    const int dst_x = x / 2;
    const int dst_y = y / 2;
    const int dst_idx = dst_x * (height / 2) + dst_y;
    dst[dst_idx] = sum;
}
