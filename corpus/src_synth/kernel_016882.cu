// task: Propagate 2D Majority Rule CA next state for `int8` cells with Moore neighborhood and absorbing boundaries, using `bool` states internally.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool moore_majority(int8_t cell, int8_t* neighbors) {
    bool count = 0;
    for (int i = 0; i < 8; ++i) {
        if (neighbors[i] == 1) ++count;
    }
    return count > 3;
}

extern "C" __global__ void kernel_entry(int8_t* d_cells, int8_t* d_next, const int width, const int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x + (long long)blockIdx.y * blockDim.y * gridDim.x * blockDim.x;
    
    if (idx >= static_cast<long long>(width * height)) return;

    __shared__ int8_t shared_cells[3][3];
    int8_t* neighbors = &shared_cells[1][1];

    const int x = idx % width;
    const int y = idx / width;

    // Load neighbors into shared memory
    if (x > 0 && x < width - 1) {
        shared_cells[1][0] = d_cells[idx - 1];
        shared_cells[1][2] = d_cells[idx + 1];
    }
    if (y > 0 && y < height - 1) {
        neighbors[-1] = d_cells[idx - width];
        neighbors[1] = d_cells[idx + width];
    }
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        neighbors[0] = d_cells[idx - width - 1];
        neighbors[2] = d_cells[idx - width + 1];
        neighbors[-2] = d_cells[idx + width - 1];
        neighbors[2] = d_cells[idx + width + 1];
    }

    // Introduce a RAW race by removing the __syncthreads()
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        bool next_state = moore_majority(d_cells[idx], neighbors);
        d_next[idx] = next_state ? 1 : 0;
    }
}
