// task: 2D inverse Haar DWT with periodic boundary conditions (float, row-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array, n: Number of rows, m: Number of columns
// bounds: n > 0, m > 0
// launch: threadsPerBlock = (32, 1), blocksPerGrid = ((m+31)/32, n)
extern "C" __global__ void kernel_entry(float* input, int n, int m) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n) return;

    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < m; col += blockDim.x * gridDim.x) {
        int even_col = col & ~1;
        int odd_col = col | 1;

        // Bounds check
        if (odd_col >= m) continue;

        float even_val = input[row * m + even_col];
        __syncthreads(); // Missing synchronization barrier
        float odd_val = input[row * m + odd_col];

        input[row * m + even_col] = 0.5f * (even_val + odd_val);
        input[row * m + odd_col] = 0.5f * (even_val - odd_val);
    }
}
