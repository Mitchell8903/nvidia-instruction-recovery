// task: Batched element-wise vector addition (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = input1[idx] + input2[idx];
}
