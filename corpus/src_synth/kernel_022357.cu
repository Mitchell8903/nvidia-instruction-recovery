// task: Accumulate pheromone updates for multiple ants in a block-local buffer (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromones, float* updates, int num_ants) {
    int ant = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant >= num_ants) return;

    // Block-local buffer to accumulate updates
    extern __shared__ float local_updates[];

    // Initialize block-local buffer
    local_updates[threadIdx.x] = 0.0f;
    __syncthreads();

    // Accumulate updates for the current ant in the block-local buffer
    if (ant < num_ants) {
        local_updates[threadIdx.x] += updates[ant];
    }
    __syncthreads();

    // Reduce block-local buffer to a single value and store it in global memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_updates[threadIdx.x] += local_updates[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        pheromones[blockIdx.x] += local_updates[0];
    }
}
