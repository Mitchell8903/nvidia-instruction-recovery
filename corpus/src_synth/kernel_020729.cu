// task: Batch Normalization forward pass (inference mode)
// injection_type: oob_write

#include <cuda_runtime.h>

#define EPSILON 1e-5f

__device__ float batch_norm_forward(float x, float mean, float var) {
    return (x - mean) / sqrt(var + EPSILON);
}

extern "C" __global__ void kernel_entry(
    const float * __restrict__ input,
    const float * __restrict__ mean,
    const float * __restrict__ inv_var,
    float * __restrict__ output,
    int N
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injection: Change "<" to "<="
        output[idx] = batch_norm_forward(input[idx], mean[0], inv_var[0]);
    }
}
