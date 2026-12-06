// task: Critical clearing time estimation (repeated simulations with varying fault durations)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f_in: input fault duration in seconds
// bounds: 0 <= f_in <= 1000
// launch: grid-stride loop, one thread per simulation

__device__ float calculate_critical_clearing_time(float fault_duration) {
    // Example calculation: critical clearing time is twice the fault duration
    return fault_duration * 2.0f;
}

extern "C" __global__ void kernel_entry(float* results, float f_in) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= gridDim.x * blockDim.x) {
        return;
    }

    // Calculate critical clearing time for the given fault duration
    float critical_clearing_time = calculate_critical_clearing_time(f_in);

    // Introduce barrier divergence
    if (threadIdx.x < 128) { __syncthreads(); } // Only half of the threads participate in the barrier

    // Store result in global memory
    results[index] = critical_clearing_time;
}
