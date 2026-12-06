// task: Generate `int` random numbers for selecting `int` event handler from an array of pointers (XORoshiro, per-thread).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   event_handlers - array of pointers to int event handlers, size - number of event handlers, seed0 - initial seed for XORoshiro, seed1 - initial seed for XORoshiro
// bounds: 0 <= idx < gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must be less than or equal to the number of elements in the event_handlers array

extern "C" __global__ void kernel_entry(int** event_handlers, int size, unsigned long long seed0, unsigned long long seed1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // XORoshiro random number generator
    unsigned long long s0 = seed0 + idx;
    unsigned long long s1 = seed1 + idx;
    unsigned long long result = 0;

    for (int i = 0; i < 64; ++i) {
        const unsigned long long s0_rot13 = ((s0 << 25) | (s0 >> 39));
        result ^= s0 ^ s1;
        s0 = s1;
        s1 = s1 ^ s0_rot13 ^ (s1 << 27);
    }

    const int handler_idx = result % size;
    __syncthreads(); // Remove this line to introduce a raw data race
    event_handlers[idx] = &event_handlers[handler_idx][idx];
}
