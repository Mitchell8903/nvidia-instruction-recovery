// task: Calculate `double` inverse square root using `__dsqrt_rn` followed by `__rcp_rn`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *output, double *input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = 1.0 / sqrt(input[idx]); // Replaced atomicAdd with non-atomic write
}
