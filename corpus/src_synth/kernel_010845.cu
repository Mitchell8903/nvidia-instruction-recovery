// task: Simulate credit portfolio losses (float, shared memory for firm values)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* firm_values - input array of firm values, size N
// bounds: N > 0
// launch: block_size * grid_size >= N

extern "C" __global__ void kernel_entry(float* firm_values) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int N = blockDim.x * gridDim.x;

    if (tid < N) {
        float value = firm_values[tid];
        // Example operation: square the firm value
        value = value * value;

        if (threadIdx.x % 2 == 0) { __syncthreads(); }

        // Store the result back to global memory
        firm_values[tid] = value;
    }
}
