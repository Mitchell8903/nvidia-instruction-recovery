// task: Binarize 8x8 float difference matrix based on mean of differences for dHash
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_diffs: pointer to input 8x8 float difference matrix, output_hash: pointer to output 8-bit hash value
// bounds: input_diffs is a valid pointer to an 8x8 matrix of floats, output_hash is a valid pointer to a single byte
// launch: gridDim.x = blockDim.x = gridDim.y = blockDim.y = 1

__device__ float mean(float* diffs) {
    float sum = 0.0f;
    for (int i = 0; i < 64; ++i) {
        sum += diffs[i];
    }
    return sum / 64.0f;
}

extern "C" __global__ void kernel_entry(const float* input_diffs, char* output_hash) {
    // Ensure bounds
    if (blockIdx.x >= gridDim.x || blockIdx.y >= gridDim.y || threadIdx.x >= blockDim.x || threadIdx.y >= blockDim.y) return;

    const int diff_idx = threadIdx.y * 8 + threadIdx.x;
    float diffs[64];
    for (int i = 0; i < 64; ++i) {
        diffs[i] = input_diffs[diff_idx * 64 + i];
    }

    // Removed __syncthreads()

    // Calculate mean
    float diff_mean = mean(diffs);

    // Binarize
    char hash_val = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            if (diffs[i * 8 + j] > diff_mean) {
                hash_val |= 1 << (7 - (i * 8 + j));
            }
        }
    }

    // Store result
    output_hash[blockIdx.x * blockDim.x + blockIdx.y * blockDim.y] = hash_val;
}
