// task: Perform 2D DWT level 1 on `float` blocks and embed watermark into HH sub-band.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_block [input 2D float block of size MxN], watermark [1D float array of length 4], output_block [output 2D float block of size MxN]
// bounds: M and N must be powers of 2, at least 4
// launch: gridDim.x = (M + 3) / 4, blockDim.x = 4; gridDim.y = (N + 3) / 4, blockDim.y = 4

extern "C" __global__ void kernel_entry(float* input_block, float* watermark, float* output_block) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < gridDim.y * blockDim.y && col < gridDim.x * blockDim.x) {
        int M = gridDim.y * blockDim.y;
        int N = gridDim.x * blockDim.x;

        // Perform 2D DWT level 1
        float a1 = input_block[row * N + col];
        float a2 = input_block[row * N + (col + N / 4)]; // Out-of-bounds read here
        float a3 = input_block[(row + M / 4) * N + col];
        float a4 = input_block[(row + M / 4) * N + (col + N / 4)];

        float h1 = (a1 + a2 + a3 + a4) * 0.5f;
        float h2 = (a1 - a2 + a3 - a4) * 0.5f;
        float v1 = (a1 + a3 + a2 + a4) * 0.5f;
        float v2 = (a1 - a3 - a2 + a4) * 0.5f;

        // Embed watermark into HH sub-band
        if (row >= M / 2 && col >= N / 2) {
            int wm_idx = ((row - M / 2) % 2) * 2 + ((col - N / 2) % 2);
            h1 += watermark[wm_idx] * 0.1f;
        }

        // Store the transformed block
        output_block[row * N + col] = h1;
        output_block[row * N + (col + N / 4)] = h2;
        output_block[(row + M / 4) * N + col] = v1;
        output_block[(row + M / 4) * N + (col + N / 4)] = v2;
    }
}
