// task: General: Scatter float elements to specified indices
// injection_type: safe

#include <cuda_runtime.h>

__device__ void scatter(float* output, const float* input, int* indices, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    int idx = atomicAdd(indices + index, 1);
    if (idx < n) output[idx] = input[index];
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int* indices, int n) {
    scatter(output, input, indices, n);
}
