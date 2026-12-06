// task: Evaluate constrained float fitness with a repair mechanism.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float repair(float val, float lower_bound, float upper_bound) {
    if (val < lower_bound) return lower_bound;
    if (val > upper_bound) return upper_bound;
    return val;
}

extern "C" __global__ void kernel_entry(char* fitness, float* values, float lower_bound, float upper_bound, int num_values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_values - 1) return; // Changed from '>= num_values' to '> num_values'

    fitness[idx] = repair(values[idx], lower_bound, upper_bound);
}
