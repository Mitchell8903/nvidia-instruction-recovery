// task: Calculate 1D ECA Rule 126 next state for bit-packed `uint32` cells, processing 32 cells per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   bits: input bit-packed cells, state: output next state
// bounds: gridDim.x * blockDim.x * 32 must be a multiple of the number of cells
// launch: one block per row, each thread processes 32 cells

extern "C" __global__ void kernel_entry(unsigned int* bits, unsigned int* state) {
    const long long idx = blockIdx.x * blockDim.x * 32 + threadIdx.x * 32;
    if (idx >= blockDim.x * gridDim.x * 32) return;

    unsigned int cell = bits[idx];
    for (int i = 0; i < 32; ++i) {
        bool left = (i > 0) ? ((cell >> (i - 1)) & 1) : ((cell >> 31) & 1);
        bool center = (cell >> i) & 1;
        bool right = (i <= 31) ? ((cell >> (i + 1)) & 1) : 0; // Injection: change '<' to '<='

        if (left && !center && !right) {
            state[idx / 32] |= (1u << (31 - i));
        } else if (!left && center && right) {
            state[idx / 32] |= (1u << (31 - i));
        }
    }
}
