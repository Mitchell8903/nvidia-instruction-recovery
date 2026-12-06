// task: 2D forward Db10 DWT row-wise on float data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height) return;

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;

    int idx_in = row * width + col;
    int idx_out = idx_in;

    // Perform Db10 DWT on the row
    float h0 = input[idx_in];
    float h1 = input[idx_in + 1];

    output[idx_out + 1] = (h0 - h1) * sqrt(2.0f / 8.0f); // Reordered write
    output[idx_out] = (h0 + h1) * sqrt(2.0f / 8.0f);

    __syncthreads();
}
