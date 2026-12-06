// task: Winograd transformation for weights (B_T*g*B), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* B_T, const float* g, const float* B, float* result, int width, int height) {
    __shared__ float s_B_T[32][4];
    __shared__ float s_g[32][16];
    __shared__ float s_B[32][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        // Load B_T and g into shared memory
        s_B_T[threadIdx.y][threadIdx.x] = B_T[row * width + col];
        s_g[threadIdx.y][threadIdx.x] = g[(col / 4) * 16 + (threadIdx.x % 4)];

        // Initialize result to zero
        result[row * width + col] = 0.0f;

        __syncthreads();

        // Winograd transformation: B_T * g * B
        for (int k = 0; k < 16; ++k) {
            float sum = 0.0f;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    int B_T_idx = ((threadIdx.y + i) % 32) * width + (col + j) % width;
                    int g_idx = ((k / 4) * 16 + (i % 4)) + k % 4;
                    int B_idx = row * width + ((col + j) % width);
                    sum += s_B_T[(threadIdx.y + i) % 32][j] * s_g[i % 4][g_idx]; // Out-of-bounds read here
                }
            }
            result[row * width + col] += sum;
        }

        __syncthreads();
    }
}
