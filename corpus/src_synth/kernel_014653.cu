// task: Generate uniform unsigned int numbers (Xorshift32) using __shfl_sync for warp-wide state updates.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: Initial seed value for xorshift32
// bounds: seed must be non-zero to avoid infinite loops
// launch: 1D block, grid size does not affect operation

extern "C" __global__ void kernel_entry(unsigned int *output, unsigned int seed) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 0x1F;

    // Initialize state
    unsigned int x = seed + (tid << 2);
    
    // Warp-wide xorshift32 algorithm
    for (int i = 0; i < 5; ++i) {
        x ^= __shfl_sync(0xFFFFFFFF, x, lane ^ 1, 32);
        x = (x >> 7) | (x << 25);
        x ^= __shfl_sync(0xFFFFFFFF, x, lane ^ 4, 32);
        x = (x >> 13) | (x << 19);
        x ^= __shfl_sync(0xFFFFFFFF, x, lane ^ 8, 32);
    }

    // Remove the synchronization barrier here
    // __syncthreads();

    // Write output
    output[tid] = x;
}
