// task: Simulate `int` cellular automaton step, updating `int8_t` cell states using shared memory for neighbors
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prev_state:  previous state of cells (input)
//         next_state:  updated state of cells (output)
//         width:       grid width
//         height:      grid height
// bounds: non-empty grid, square dimensions
// launch: min(1024, width*height) threads per block

extern "C" __global__ void kernel_entry(const int8_t* prev_state, int8_t* next_state, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    __shared__ int8_t shared[32][32];

    // Load neighbors into shared memory
    int sh_row = threadIdx.y - 1 + 16;
    int sh_col = threadIdx.x - 1 + 16;
    if (sh_row >= 0 && sh_row < 32) {
        if (sh_col >= 0 && sh_col < 32) {
            shared[sh_row][sh_col] = prev_state[row * width + col];
        } else {
            shared[sh_row][sh_col] = 0;
        }
    }

    __syncthreads();

    // Update cell state using neighbors
    int count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            count += shared[sh_row + i][sh_col + j];
        }
    }

    // Apply cellular automaton rule
    next_state[row * width + col] = (count == 3) ? threadIdx.x : 0; // WAW race introduced here

    __syncthreads();
}
