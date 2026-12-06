// task: Update 2D Lenia next state for `float` cells, incorporating a global "friction" parameter.
// injection_type: oob_write

// args:   [in] float* prev_state - pointer to previous state grid
//         [out] float* next_state - pointer to next state grid
//         [in] int width - width of the grid
//         [in] int height - height of the grid
//         [in] float friction - global friction parameter
// bounds: prev_state and next_state must be initialized and allocated with dimensions width x height
// launch: gridDim.x * blockDim.x should be at least width, gridDim.y * blockDim.y should be at least height

extern "C" __global__ void kernel_entry(float* prev_state, float* next_state, int width, int height, float friction) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    // Calculate the sum of neighbors
    float sum_neighbors = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long neighbor_idx = idx + i;
            long long neighbor_idy = idy + j;

            if (neighbor_idx >= width || neighbor_idy >= height || (i == 0 && j == 0)) continue;

            sum_neighbors += prev_state[neighbor_idy * width + neighbor_idx];
        }
    }

    // Update the next state with friction
    next_state[idy * width + idx] = prev_state[idy * width + idx] + sum_neighbors - friction; // out-of-bounds write
}
