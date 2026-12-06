// task: Simulate congestion points in warehouse (int, queueing model step, PRNG).
// injection_type: safe

#include <cuda_runtime.h>

// args:   capacity: int - max number of items in the buffer
// bounds: capacity > 0
// launch: (N, 1, 1)
extern "C" __global__ void kernel_entry(int* buffer, int capacity, int step, unsigned int* prng_state) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    // PRNG to simulate congestion
    unsigned int state = prng_state[idx];
    state *= 1664525;
    state += 1013904223;
    prng_state[idx] = state;
    int congestion = (state >> 16) % capacity;

    // Queueing model step
    if (buffer[idx] > 0) {
        buffer[idx]--;
        if (congestion > 0) {
            buffer[(idx + congestion) % capacity]++;
        }
    }

    __syncthreads();
}
