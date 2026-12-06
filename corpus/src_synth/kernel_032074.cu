// task: Update vehicle states using shared memory for a small neighborhood of cells (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   prev_state: [input] pointer to previous state array, int* 
//         next_state: [output] pointer to next state array, int* 
//         width:    [in] width of the grid, int
//         height:   [in] height of the grid, int
//         x:        [in] x-coordinate of current cell, int
//         y:        [in] y-coordinate of current cell, int
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop for (x, y)

__device__ void update_cell(int* prev_state, int* next_state, int width, int height, int x, int y) {
    __shared__ int shared[3][3];

    // Load neighbors into shared memory
    int i = threadIdx.y + blockIdx.y * blockDim.y;
    int j = threadIdx.x + blockIdx.x * blockDim.x;

    if (i >= 0 && i < height && j >= 0 && j < width) {
        shared[threadIdx.y + 1][threadIdx.x + 1] = prev_state[i * width + j];
    } else {
        shared[threadIdx.y + 1][threadIdx.x + 1] = 0; // Boundary condition
    }

    // Remove the synchronization barrier
    // __syncthreads();

    // Update current cell's state based on neighbors
    int sum = shared[0][1] + shared[2][1] +
              shared[1][0] + shared[1][2] +
              shared[1][1] * 3; // Assuming a simple rule

    next_state[y * width + x] = sum % 4; // Example update
}

extern "C" __global__ void kernel_entry(int* prev_state, int* next_state, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        update_cell(prev_state, next_state, width, height, x, y);
    }
}
