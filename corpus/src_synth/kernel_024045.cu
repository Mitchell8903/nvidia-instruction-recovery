// task: Batched Bisection for N intervals, with each block working on a fixed number of problems
// injection_type: divergent_thread

// args:   float* intervals - input intervals [a_i, b_i] to bisect
// bounds: intervals is always divisible by blockDim.x * gridDim.x
// launch: (num_intervals + blockDim.x * gridDim.x - 1) / (blockDim.x * gridDim.x)

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* intervals, float* results, int num_intervals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_intervals) return;

    float a = intervals[idx];
    float b = intervals[idx + 1];

    while ((b - a) > 1e-6f) {
        float mid = (a + b) / 2.0f;
        if (threadIdx.x < blockDim.x / 2 && intervals[idx + 2] < mid) { // divergent barrier
            b = mid;
        } else {
            a = mid;
        }
    }

    results[idx] = (a + b) / 2.0f;
}
