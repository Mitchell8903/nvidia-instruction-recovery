// task: MC path generation, updating RNG state in global memory atomically (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rng_state: pointer to a float array holding the RNG states
// bounds: each thread updates one unique element in the array
// launch: grid-stride loop, one thread per element

__device__ void update_rng(float *rng_state, int tid) {
    // Simple example of updating RNG state (e.g., incrementing)
    float old_value = rng_state[tid];
    __syncthreads();  // Removed to introduce WAR data race
    rng_state[tid] = old_value + 0.1f;
}

extern "C" __global__ void kernel_entry(float *rng_state) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    update_rng(rng_state, tid);
}
