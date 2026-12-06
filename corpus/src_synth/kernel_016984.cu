// task: Simulate 1D ECA Rule 146 next state for `int8` cells with periodic boundaries, using `unsigned char` for states.
// injection_type: divergent_thread

// args:   [in]  prev_state: Pointer to previous generation's cell states
//         [out] next_state: Pointer to next generation's cell states
//         [in]  width:      Number of cells in the grid (periodic boundary)
// bounds: width > 0, prev_state and next_state are at least width bytes long
// launch: width is a multiple of blockDim.x

__device__ unsigned char apply_rule(unsigned char left, unsigned char center, unsigned char right) {
    return ((left == 1 && center == 0 && right == 0) ||
            (left == 0 && center == 1 && right == 0) ||
            (left == 0 && center == 0 && right == 1)) ? 1 : 0;
}

extern "C" __global__ void kernel_entry(const unsigned char* prev_state, unsigned char* next_state, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Apply periodic boundary conditions
    unsigned char left = prev_state[(idx - 1 + width) % width];
    unsigned char center = prev_state[idx];
    unsigned char right = prev_state[(idx + 1) % width];

    if (threadIdx.x < width / 2) {
        next_state[idx] = apply_rule(left, center, right);
    }

    __syncthreads(); // Divergent barrier
}
