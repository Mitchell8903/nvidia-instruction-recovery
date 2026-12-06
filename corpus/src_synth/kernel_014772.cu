// task: Generate uniform float numbers (Xorshift32) with __syncwarp() for partial warp state updates.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *output, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned int state = idx ^ 123456789u; // Initial seed
    for (int i = 0; i < 32; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
    }

    __shared__ unsigned int shared_state[32];
    shared_state[threadIdx.x] = state;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            shared_state[threadIdx.x] ^= shared_state[threadIdx.x + offset];
        }
        __syncwarp();
    }

    output[idx * sizeof(float)] = *(float*)&shared_state[1]; // Out-of-bounds write
}
