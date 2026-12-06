// task: Memory set to zero (float tensor)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, int size) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    output[index] = 0.0f;
}
