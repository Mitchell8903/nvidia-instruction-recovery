// task: Compute Laplacian 5x5 filter (half, shared memory tiled)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ float shared[5][5];

    // Load input data into shared memory with bounds checking
    if (idy < height && idx < width) {
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int xi = idx + j;
                int yi = idy + i;
                if (xi >= 0 && xi < width && yi >= 0 && yi < height) {
                    shared[i + 2][j + 2] = input[yi * width + xi];
                } else {
                    shared[i + 2][j + 2] = 0.0f;
                }
            }
        }
    }

    __syncthreads();

    // Compute Laplacian filter with bounds checking
    if (idy < height && idx < width) {
        float laplacian = -4.0f * shared[2][2];
        for (int i = 0; i <= 4; ++i) {
            for (int j = 0; j <= 4; ++j) {
                if (!(i == 2 && j == 2)) {
                    laplacian += shared[i][j];
                }
            }
        }

        output[idy * width + idx] = laplacian;
    }
}
