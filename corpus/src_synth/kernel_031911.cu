// task: Perform a block-wise broadcast of traffic signal state (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state: shared state to broadcast
// bounds: gridDim.x = number of blocks, blockDim.x = size of each block
// launch: one block per lane, block size must be power of 2

__device__ int get_lane_id() {
    return threadIdx.x & (blockDim.x - 1);
}

extern "C" __global__ void kernel_entry(int* state) {
    const int lane = get_lane_id();
    const int warp = threadIdx.x / warpSize;

    // Initialize shared memory
    extern __shared__ int s_state[];
    s_state[lane] = state[0];

    // Broadcast state within the block
    if (lane == 0) {
        s_state[0] = state[0];
    }
    for (int offset = 1; offset < warpSize; offset *= 2) {
        int src_lane = lane - offset;
        if (src_lane >= 0) {
            s_state[lane] |= s_state[src_lane];
        }
    }

    // Synchronize all threads in the block
    __syncthreads();

    // Write the result back to global memory
    state[0] = s_state[lane];
}
