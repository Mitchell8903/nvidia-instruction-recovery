// task: Fuse `float` 2D DWT level 3 with adaptive watermark embedding based on sub-band energy.
// injection_type: oob_write

#include <cuda_runtime.h>

#define WAVELET_SIZE 8

__device__ float compute_energy(float* block, int size) {
    float energy = 0;
    for (int i = 0; i < size; ++i) {
        energy += block[i] * block[i];
    }
    return energy;
}

extern "C" __global__ void kernel_entry(float* dwt_blocks, float* watermarks, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int row = idx / width;
        int col = idx % width;

        // Calculate the energy of the DWT block
        float dwt_block[WAVELET_SIZE * WAVELET_SIZE];
        for (int i = 0; i < WAVELET_SIZE * WAVELET_SIZE; ++i) {
            int block_row = row * WAVELET_SIZE + i / WAVELET_SIZE;
            int block_col = col * WAVELET_SIZE + i % WAVELET_SIZE;
            dwt_block[i] = dwt_blocks[block_row * width + block_col];
        }
        float energy = compute_energy(dwt_block, WAVELET_SIZE * WAVELET_SIZE);

        // Embed the watermark based on the energy
        int watermark_idx = row * width + col;
        output[idx + 1] = dwt_block[0] + (watermark_idx < width * height / 2 ? watermarks[watermark_idx] : -watermarks[watermark_idx]) * energy; // Out-of-bounds write here
    }
}
