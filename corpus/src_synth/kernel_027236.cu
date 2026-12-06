// task: Compute 8x8 Forward DCT using row-column decomposition with shared memory (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input 8x8 float matrix, out: output 8x8 float matrix
// bounds: gridDim.x = blockDim.x = 1, blockDim.y = blockDim.z = 1
// launch: 1D launch with block size (1,1,1)
extern "C" __global__ void kernel_entry(float* in, float* out) {
    const int idx = threadIdx.x;
    if (idx >= 8) return;

    __shared__ float s_in[64];
    __shared__ float s_out[64];

    // Load data into shared memory
    for (int i = 0; i < 8; ++i) {
        s_in[idx + i * 8] = in[idx + i * 8];
    }
    __syncthreads();

    // Row DCT
    float row_dct[64];
    for (int j = 0; j < 8; ++j) {
        int row_idx = idx + j * 8;
        if (row_idx >= 64) continue;

        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            sum += s_in[row_idx + k] * cosf((2.0f * threadIdx.x + 1.0f) * k * M_PI / 16.0f);
        }
        row_dct[j * 8 + idx] = sum;
    }

    // Column DCT
    for (int j = 0; j < 8; ++j) {
        int col_idx = j + idx * 8;
        if (col_idx >= 64) continue;

        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            sum += row_dct[j * 8 + k] * cosf((2.0f * threadIdx.y + 1.0f) * k * M_PI / 16.0f);
        }
        // Remove the if (threadIdx.x == 0) guard to introduce a WAW race
        s_out[col_idx] = sum;
    }

    // Store result
    for (int i = 0; i < 8; ++i) {
        out[idx + i * 8] = s_out[idx + i * 8];
    }
}
