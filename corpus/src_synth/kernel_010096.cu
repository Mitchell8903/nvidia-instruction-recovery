// task: Store intermediate discounted payoffs (float) in shared memory for further processing by cooperative group.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    extern __shared__ float shared[];

    if (tid >= N) return;

    // Load data into shared memory
    shared[tid] = input[bid * bdim + tid];
    // Removed the syncthreads() here to introduce WAR race

    // Perform computation using shared memory
    float result = 0.0f;
    for (int i = tid; i < N; i += bdim) {
        result += shared[i] * 0.95f; // Example discount factor
    }

    // Store the result back to global memory
    output[bid] = result;
}
