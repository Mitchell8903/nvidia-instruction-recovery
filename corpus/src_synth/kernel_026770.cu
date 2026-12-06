// task: Binarize 8x8 float grid based on an absolute deviation from the mean for aHash-like output
// injection_type: safe

#include <cuda_runtime.h>

// args:   input (float*): Input 8x8 grid, output (char*): Binarized output 1x8 array
// bounds: None
// launch: Grid size of at least 1 block; Block size of exactly 64 threads
extern "C" __global__ void kernel_entry(float *input, char *output) {
    const int tile_size = 8;
    const int tid = threadIdx.x;

    // Calculate global index
    long long g_idx = (blockIdx.y * gridDim.x + blockIdx.x) * tile_size * tile_size + tid;

    __shared__ float s_data[tile_size * tile_size];
    __syncthreads();

    // Load data into shared memory
    if (tid < tile_size * tile_size) {
        s_data[tid] = input[g_idx];
    }
    __syncthreads();

    // Compute mean of the block
    float sum = 0.0f;
    for (int i = 0; i < tile_size * tile_size; ++i) {
        sum += s_data[i];
    }
    float mean = sum / (tile_size * tile_size);

    // Binarize based on absolute deviation from the mean
    if (tid < tile_size) {
        char bin_val = (s_data[tid] - mean > 0.0f) ? 1 : 0;
        output[blockIdx.x * tile_size + tid] = bin_val;
    }
}
