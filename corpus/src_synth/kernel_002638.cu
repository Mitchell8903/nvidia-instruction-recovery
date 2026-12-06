// task: Finalize output of batched 2D C2R IFFT for float data, applying scaling
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int num_batches,
    int rows,
    int cols)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_batches * rows * cols) return;

    long long batch_idx = idx / (rows * cols);
    long long row_idx = (idx % (rows * cols)) / cols;
    long long col_idx = idx % cols;

    // Bounds check
    if (batch_idx < 0 || batch_idx >= num_batches || row_idx < 0 || row_idx >= rows || col_idx < 0 || col_idx >= cols) return;

    // Accessing input and output data safely
    int in_offset = batch_idx * rows * cols + row_idx * cols + col_idx;
    int out_offset = batch_idx * rows * cols + row_idx * cols + col_idx;

    float in_value = input[in_offset];
    // Removed __syncthreads() to introduce WAR race
    output[out_offset] = in_value * (1.0f / num_batches); // Applying scaling
}
