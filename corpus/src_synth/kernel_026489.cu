// task: Perform 1D integral of $f(x)$ defined by a piecewise function with many segments (100+), XORShift32 RNG, per-thread state, and atomic float sum.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f_values: pointer to array of function values (float)
// bounds: f_values is at least as long as segments * threads_per_block
// launch: grid size and block size must be such that segments * threads_per_block <= length of f_values
extern "C" __global__ void kernel_entry(float* f_values, int segments) {
    const int thread_id = threadIdx.x;
    const int segment_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (segment_index >= segments) return;

    float sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        int current_segment = segment_index * blockDim.x + i;
        if (current_segment < segments) {
            sum += f_values[current_segment];
        }
    }

    // Divergent barrier: __syncthreads() inside an if block
    if (thread_id % 2 == 0) { __syncthreads(); }

    // Atomic addition to ensure correctness across threads
    atomicAdd(&f_values[segment_index], sum);
}
