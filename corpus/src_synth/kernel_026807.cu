// task: Extract 8x8 DCT coefficients (excluding DC) and compute root mean square for pHash variant
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input image data, width: Image width, height: Image height, output: Pointer to store DCT coefficients and RMSE
// bounds: width and height must be powers of 2, at least 8x8
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const float* input, int width, int height, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_mem[8][8];

    // Load data into shared memory
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int index = y * width + x;
            shared_mem[i][j] = input[index];
            __syncthreads();
        }
    }

    // Perform DCT on the block
    float dct[8][8];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            dct[i][j] = 0.0f;
            for (int k = 0; k < 8; ++k) {
                for (int l = 0; l < 8; ++l) {
                    dct[i][j] += shared_mem[k][l] * cos(M_PI * (2 * i + 1) * k / 16.0) * cos(M_PI * (2 * j + 1) * l / 16.0);
                }
            }
        }
    }

    // Compute RMSE
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            sum += dct[i][j] * dct[i][j];
        }
    }

    int index = y * width + x;
    output[index] = sqrt(sum / 64.0);
}
