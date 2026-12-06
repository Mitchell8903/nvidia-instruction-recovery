// task: Simulate agent death probability (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   time_step: int - current simulation time step
// bounds: time_step >= 0
// launch: grid-stride loop, one thread per time step

__device__ float death_probability(int time_step) {
    // Example death probability function
    return 1.0f / (time_step + 1);
}

extern "C" __global__ void kernel_entry(float* output, int* time_steps, int num_time_steps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_time_steps) {  // Injection: changed '<' to '<='
        float prob = death_probability(time_steps[idx]);
        output[idx] = prob;         // Injection: no change
    }
}
