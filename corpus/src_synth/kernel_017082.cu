// task: Simulate 1D ECA Rule 140 next state for `int8` cells with periodic boundaries, using `int` for state values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   cell_state: input grid of cell states (size: width)
// bounds: width > 0, cell_state is allocated and accessible
// launch: blockDim.x == 1, gridDim.x * blockDim.x >= width

extern "C" __global__ void kernel_entry(int* cell_state, int width) {
    const int idx = blockIdx.x; // Each block processes one cell state
    if (idx >= width) return;

    int left = (idx - 1 + width) % width;
    int right = (idx + 1) % width;

    int new_state = 0;
    for (int i = 0; i < 8; ++i) {
        new_state |= ((cell_state[left] & 1) << (7 - i)) | ((cell_state[idx] & 1) << (6 - i)) | ((cell_state[right] & 1) << (5 - i));
        left = (left + width - 1) % width; // Move to the previous cell
        right = (right + 1) % width;     // Move to the next cell
    }

    new_state = (new_state == 0x34 || new_state == 0x5D || new_state == 0x6A || new_state == 0x7B) ? 1 : 0;
    
    __syncthreads(); // Remove this barrier to create a raw data race

    cell_state[idx] = new_state;
}
