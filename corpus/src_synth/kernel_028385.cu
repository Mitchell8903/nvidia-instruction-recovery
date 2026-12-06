// task: Fused MFCC, Delta, Delta-Delta, and energy (C0) concatenation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to MFCC data, float*
//         delta_data - pointer to Delta data, float*
//         delta_delta_data - pointer to Delta-Delta data, float*
//         energy_data - pointer to C0 (energy) data, float*
//         output_data - pointer to output concatenated data, float*
// bounds: input_data, delta_data, delta_delta_data, energy_data must be aligned and valid for the given grid and block size
// launch: (rows_per_block * cols_per_block) x num_blocks

__device__ float compute_energy(float* mfcc_row, int length) {
    float sum = 0.0f;
    for (int i = 0; i < length; ++i) {
        sum += mfcc_row[i] * mfcc_row[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input_data, float* delta_data, float* delta_delta_data, float* energy_data, float* output_data, int rows_per_block, int cols_per_block) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows_per_block && col < cols_per_block) {
        // Concatenate MFCC, Delta, Delta-Delta, and energy
        int index = (row * cols_per_block + col) * 4;
        output_data[index] = input_data[row * cols_per_block + col];
        output_data[index + 1] = delta_data[row * cols_per_block + col];
        output_data[index + 2] = delta_delta_data[row * cols_per_block + col];
        output_data[index + 3] = energy_data[row * cols_per_block + col];
    }
}
