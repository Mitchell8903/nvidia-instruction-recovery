// task: Calculate 1D ECA Rule 60 next state for `uint8` cells with fixed boundaries, using a 1D lookup table for rules.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to current state of cells, output: pointer to next state of cells, size: number of cells
// bounds: fixed boundaries; out-of-bounds indices are treated as 0
// launch: grid-stride loop with block size <= size
extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Fixed boundary condition
    unsigned char left = (idx == 0) ? 0 : input[idx - 1];
    unsigned char center = input[idx];
    unsigned char right = (idx == size - 1) ? 0 : input[idx + 1];

    // Rule 60: 0b110
    unsigned char rule60_table[] = {0, 0, 0, 1, 1, 0, 1, 0};
    unsigned char next_state = rule60_table[(left << 2) | (center << 1) | right];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[idx] = next_state;
}
