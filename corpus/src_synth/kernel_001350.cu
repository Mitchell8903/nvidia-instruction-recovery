// task: Gradient of element-wise Sigmoid (sigmoid_grad(x) = sigmoid(x) * (1 - sigmoid(x))) for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float sigmoid_x = 1.0f / (1.0f + exp(-input[idx]));
    output[idx] = sigmoid_x * (1.0f - sigmoid_x); // OOB WRITE HERE: idx should be < n
}
