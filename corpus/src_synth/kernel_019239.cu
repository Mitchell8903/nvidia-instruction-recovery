// task: SGM path aggregation (float, diagonal BL->TR, P1/P2 from constant memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   out: output array to store aggregated results
// bounds: 0 <= row < num_rows, 0 <= col < num_cols
// launch: gridDim.x * blockDim.x >= num_rows, gridDim.y * blockDim.y >= num_cols

__device__ float load_shared(float* shared, int r, int c) {
    return shared[(r % blockDim.y) * blockDim.x + (c % blockDim.x)];
}

__device__ void store_shared(float* shared, int r, int c, float value) {
    shared[(r % blockDim.y) * blockDim.x + (c % blockDim.x)] = value;
}

extern "C" __global__ void kernel_entry(float* out, const float* P1, const float* P2, int num_rows, int num_cols) {
    extern __shared__ float sdata[];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= num_rows || col >= num_cols) return;

    float val1 = load_shared(sdata, row - 1, col - 1);
    float val2 = load_shared(sdata, row - 1, col); // Removed __syncthreads()
    float val3 = load_shared(sdata, row, col - 1);

    store_shared(sdata, row, col, fminf(val1 + P1[row * num_cols + col], val2 + P2[row * num_cols + col])); // Swap order of read and write
}
