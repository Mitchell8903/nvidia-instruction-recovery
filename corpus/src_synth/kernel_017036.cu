// task: Propagate 2D Majority Rule CA next state for `int8` cells with hexagonal neighborhood and periodic boundaries, using `int64_t` for state.
// injection_type: safe

#include <cuda_runtime.h>

__device__ int8_t count_majority(const __shared__ int8_t* sdata, int idx) {
    int majority = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i != 0 || j != 0) {
                int nidx = idx + i * 3 + j;
                nidx = (nidx + 9) % 9; // Hexagonal neighborhood modulo
                if (sdata[nidx] > majority) {
                    majority = sdata[nidx];
                }
            }
        }
    }
    return majority;
}

extern "C" __global__ void kernel_entry(int8_t* d_grid, int64_t width, int64_t height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        __shared__ int8_t sdata[9];
        int idx = row * 3 + col; // Hexagonal offset
        sdata[idx] = d_grid[row * width + col];

        __syncthreads();

        int new_state = count_majority(sdata, idx);
        d_grid[row * width + col] = new_state;
    }
}
