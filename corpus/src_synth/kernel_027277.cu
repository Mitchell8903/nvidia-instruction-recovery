// task: Batched 2D Inverse LeGall 5/3 Wavelet Transform on multiple image blocks (int)
// injection_type: oob_write

// args:   input: input data in global memory, output: output data in global memory, width: width of each block, height: height of each block, num_blocks: number of blocks
// bounds: width and height must be powers of 2, num_blocks > 0
// launch: gridDim.x * blockDim.x >= num_blocks, blockDim.y == 1

#include <cuda_runtime.h>

__device__ void inverse_legall53_transform(float* data, int width, int height) {
    __shared__ float s_data[16];

    int idx = threadIdx.x;
    if (idx < 4) {
        s_data[idx] = data[idx * 4];
        s_data[idx + 4] = data[(idx * 4) + width];
        s_data[idx + 8] = data[(idx * 4) + width * height];
        s_data[idx + 12] = data[(idx * 4) + width * (height + 1)];
    }
    __syncthreads();

    if (idx < 4) {
        float a0 = s_data[0];
        float a1 = s_data[1];
        float b0 = s_data[4];
        float b1 = s_data[5];
        float c0 = s_data[8];
        float c1 = s_data[9];
        float d0 = s_data[12];
        float d1 = s_data[13];

        s_data[0] = 0.7071 * (a0 + b0) - 0.4142 * a1;
        s_data[1] = 0.7071 * (b0 + c0) - 0.4142 * b1;
        s_data[4] = 0.7071 * (a1 + d0) - 0.4142 * a0;
        s_data[5] = 0.7071 * (b1 + d1) - 0.4142 * b0;

        data[idx * 4] = s_data[0];
        data[(idx * 4) + width] = s_data[1];
        data[(idx * 4) + width * height] = s_data[4];
        data[(idx * 4) + width * (height + 1)] = s_data[5];
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int num_blocks) {
    int block_idx = blockIdx.x;
    if (block_idx < num_blocks) {
        inverse_legall53_transform(input + block_idx * width * height, width, height);
        for (int i = 0; i <= width * height; ++i) { // oob_write injection
            output[block_idx * width * height + i] = input[block_idx * width * height + i];
        }
    }
}
