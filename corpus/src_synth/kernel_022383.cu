// task: Compute all neighbor desirability values for one ant (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data: float pointer to input data
// bounds: src_data is a 2D array with dimensions [num_rows][num_cols]
// launch: num_threads = num_rows * block_size_y

extern "C" __global__ void kernel_entry(float* src_data, int num_rows, int num_cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= num_rows) return;

    for (int col = 0; col < num_cols; ++col) {
        // Access and read the data from global memory
        float value = src_data[row * num_cols + col];

        // Example operation: compute a simple desirability score
        // This can be replaced with any valid CUDA operation
        float desirability = value * 2.0f;

        // Remove __syncthreads() to introduce the WAR race
        // __syncthreads();

        // Write the result back to global memory (optional)
        src_data[row * num_cols + col] = desirability;
    }
}
