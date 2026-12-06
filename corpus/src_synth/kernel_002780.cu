// task: Generate random numbers using a Tausworthe generator (uint state, per-warp state, __shfl_sync).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   state: Tausworthe generator state (unsigned int)
// bounds: state must be initialized and non-zero
// launch: none

extern "C" __global__ void kernel_entry(unsigned int *state) {
    unsigned int lane = threadIdx.x & 31;
    unsigned int warpId = threadIdx.x / 32;

    // Shared memory to store per-warp state
    __shared__ unsigned int s_state[3];

    if (lane == 0) {
        s_state[0] = state[warpId];
        s_state[1] = 0x8ebfdde7U;
        s_state[2] = 0x9e5bc6f2U;
    }
    __syncthreads();

    unsigned int x = s_state[0];
    unsigned int y = s_state[1];
    unsigned int z = s_state[2];

    for (int i = lane; i < 32; i += warpSize) {
        x ^= ((x << 13u) ^ (x >> 19u)) * 0xd6504f53U;
        y ^= ((y << 28u) ^ (y >> 24u)) * 0xdf90e4ebU;
        z ^= ((z << 21u) ^ (z >> 17u)) * 0xe9b5dba5U;

        unsigned int w = x ^ y ^ z;
        s_state[0] = y;
        s_state[1] = z;
        s_state[2] = w;

        // Store result in global memory without atomicity
        state[warpId * warpSize + i] = w;  // WAW race here
    }
}
