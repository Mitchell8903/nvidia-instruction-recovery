// task: Vector element-wise round to nearest integer
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = rint(input[idx]);
}
