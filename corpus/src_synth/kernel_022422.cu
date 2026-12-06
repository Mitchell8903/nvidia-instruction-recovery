// task: Generate random numbers using a single PCG generator per warp (unsigned int).
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define WARP_SIZE 32

// args:   seed: initial seed for PCG generator, state: shared memory to store generator states
// bounds: state must have at least (gridDim.x * blockDim.x / WARP_SIZE) * 4 elements
// launch: gridDim.x * blockDim.x >= WARP_SIZE
extern "C" __global__ void kernel_entry(unsigned int seed, unsigned int* state) {
    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.x / WARP_SIZE;
    unsigned int lane = tid % WARP_SIZE;

    // Initialize PCG state for this warp
    if (tid < (gridDim.x * blockDim.x / WARP_SIZE)) {
        state[tid] = seed + __umul24(wid, blockDim.x) + tid;
    }
    __syncthreads();

    unsigned int* local_state = &state[wid * 4];

    // PCG algorithm parameters
    const unsigned int multiplier = 6364136223746393253u;
    const unsigned int increment = 1442695040888963407u;

    for (unsigned int i = lane; i < WARP_SIZE; i += WARP_SIZE) {
        // Generate random number using PCG algorithm
        local_state[0] = multiplier * local_state[0] + increment;
        unsigned int result = local_state[1];
        __syncthreads();

        // Shuffle results across warp to ensure independence
        for (int j = 1; j < WARP_SIZE; j *= 2) {
            if (lane >= j) {
                result ^= __shfl_xor_sync(0xFFFFFFFF, result, j);
            }
        }

        // Store the random number in global memory (if necessary)
        if (tid < (gridDim.x * blockDim.x / WARP_SIZE)) {
            // Example: store the first 4 random numbers for each warp
            extern __shared__ unsigned int s_data[];
            s_data[tid] = result;
            __syncthreads();
            if (lane == 0) {
                state[wid * 4] = tid; // WAW race here
                state[wid * 4 + 1] = tid;
                state[wid * 4 + 2] = tid;
                state[wid * 4 + 3] = tid;
            }
        }
    }
}
