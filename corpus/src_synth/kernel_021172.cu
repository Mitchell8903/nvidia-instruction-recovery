// task: Generate a random mask for sparse updates to environment state (bool, curand)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   env_size - size of the environment state
// bounds: env_size > 0
// launch: grid-stride loop with dynamic shared memory if needed

__device__ __inline__ bool should_update(curandState* rand_state, int idx) {
    return curand_uniform(rand_state) < 0.1f;
}

extern "C" __global__ void kernel_entry(int env_size, char* mask, curandState* rand_states) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= env_size) {
        return;
    }

    curandState local_state = rand_states[idx];
    bool update = should_update(&local_state, idx);
    mask[idx] = update ? 1 : 0;

    // Removed __syncthreads() here
}
