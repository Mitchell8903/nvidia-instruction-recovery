// task: Generate uniform int numbers (Xorshift32) for random writes to a sparse data structure.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial seed value for Xorshift32
// bounds: None
// launch: Any valid grid and block size

__device__ unsigned xorshift32(unsigned *state) {
    unsigned x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

extern "C" __global__ void kernel_entry(int *data, int *indices, int size, unsigned seed) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    // Initialize shared state
    __shared__ unsigned shared_state[1];
    shared_state[0] = seed + tid;
    __syncthreads();

    // Compute random number using Xorshift32
    unsigned r = xorshift32(&shared_state[0]);

    // Perform safe write to sparse data structure
    int idx = indices[tid];
    if (idx >= 0 && idx < size) {
        data[idx] = static_cast<int>(r);
    }
}
