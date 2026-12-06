// task: Apply discount factor (float) to an array of option payoffs in-place.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* payoffs, float discount_factor, int num_payoffs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_payoffs) return;

    payoffs[idx] *= discount_factor;
}
