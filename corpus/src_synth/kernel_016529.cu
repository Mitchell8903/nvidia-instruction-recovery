// task: Seed per-block PCG32 `unsigned int` RNG states using a global counter (atomic_add)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed_global: Global atomic counter for seeding
// bounds: N/A
// launch: Launch with grid stride loop to ensure full coverage

extern "C" __global__ void kernel_entry(unsigned int* seed_global, unsigned int* out_states) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Seed per-block PCG32 RNG states using a global counter
    unsigned int state = atomicAdd(seed_global, 1);
    
    __syncthreads(); // Remove this barrier to introduce race

    // Initialize the first state for the block
    out_states[tid] = state; // Race condition here
}
