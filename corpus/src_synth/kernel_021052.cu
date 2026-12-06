// task: Compute rewards for surviving N steps without collision (float, int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   step_count: number of steps survived
// bounds: 0 <= step_count <= MAX_STEPS
// launch: block_size must be power of 2 and less than or equal to MAX_THREADS
extern "C" __global__ void kernel_entry(int step_count, float* rewards) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int max_threads_per_block = blockDim.x;

    if (tid >= max_threads_per_block || bid * max_threads_per_block + tid >= step_count) {
        return;
    }

    // Compute reward for surviving one step
    rewards[bid * max_threads_per_block + tid] = 1.0f; // Simplified reward calculation

    __syncthreads(); // Missing barrier
}
