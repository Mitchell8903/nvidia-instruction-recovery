// task: Gradient accumulation for float32 via atomic additions
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void accumulate_gradient(float* __restrict__ grad, const float* __restrict__ val, int idx) {
    atomicAdd(grad + idx, val[idx]); // Original line
}

extern "C" __global__ void kernel_entry(float* __restrict__ grad, const float* __restrict__ val, int N) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= N; i += blockDim.x * gridDim.x) { // Change "<" to "<="
        accumulate_gradient(grad, val, i);
    }
}
