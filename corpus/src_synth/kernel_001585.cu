// task: Element-wise ReLU activation for float32
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    output[idx] = fmaxf(shared_input[threadIdx.x], 0.0f); // OOB write here
}
