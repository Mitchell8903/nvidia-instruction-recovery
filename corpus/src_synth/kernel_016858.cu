// task: Simulate 1D ECA Rule 184 (Traffic Model) next state for int8 cells with periodic boundaries.
// injection_type: raw_data_race

// args:   char* in_data - input data array of size at least gridDim.x * blockDim.x
// bounds: no assumptions on cell values, output wraps around
// launch: gridDim.x * blockDim.x >= 2 for non-empty input

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    long long left_idx = (long long)idx - 1;
    long long right_idx = (long long)idx + 1;

    // Wrap around
    left_idx = (left_idx + gridDim.x * blockDim.x) % (gridDim.x * blockDim.x);
    right_idx = right_idx % (gridDim.x * blockDim.x);

    char left_cell = in_data[left_idx];
    char right_cell = in_data[right_idx];

    int state = (int)(left_cell | right_cell | (left_cell << 1) | (right_cell >> 1));
    char next_state;

    switch (state) {
        case 0: next_state = 0; break;
        case 1: next_state = 0; break;
        case 2: next_state = 1; break;
        case 3: next_state = 0; break;
        case 4: next_state = 1; break;
        case 5: next_state = 1; break;
        case 6: next_state = 1; break;
        case 7: next_state = 0; break;
        default: next_state = 0; break;
    }

    // Introduce raw data race
    in_data[idx] = next_state; // Remove __syncthreads() here
}
