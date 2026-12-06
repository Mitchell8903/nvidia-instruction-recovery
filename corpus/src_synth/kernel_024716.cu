// task: Compute gradient for `int8` quantized linear regression using `double` accumulation.
// injection_type: safe

#include <cuda_runtime.h>

__device__ double calculate_gradient(int8_t input, int8_t weight) {
    return static_cast<double>(input * weight);
}

extern "C" __global__ void kernel_entry(
    const int8_t* __restrict__ inputs,
    const int8_t* __restrict__ weights,
    double* __restrict__ gradients,
    int num_samples
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(num_samples)) return;

    double grad = calculate_gradient(inputs[index], weights[index]);
    gradients[index] = grad;
}
