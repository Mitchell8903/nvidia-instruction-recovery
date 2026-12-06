// task: Compute gradient of Tanh (dY/dX for X=tanh(X))
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = input[idx];
    float tanh_x = tanhf(x);
    float grad_tanh = 1.0f - tanh_x * tanh_x;
    output[idx] = grad_tanh;
}
