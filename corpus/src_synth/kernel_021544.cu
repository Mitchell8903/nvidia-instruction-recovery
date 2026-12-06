// task: Calculate float `pb` for weight vector based on fitness difference
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pb, const float* fitness_diffs, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 1) return; // Original: if (idx >= n)

    pb[idx] = fitness_diffs[idx + 1]; // Original: pb[idx] = fitness_diffs[idx]
}
