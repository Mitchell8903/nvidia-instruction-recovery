// task: Element-wise logical OR for boolean tensors
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input1, char* input2, char* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    output[idx] = input1[idx] || input2[idx];
}
