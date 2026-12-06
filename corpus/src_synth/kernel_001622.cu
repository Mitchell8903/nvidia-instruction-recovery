// task: Element-wise scalar multiplication for half precision
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void multiply_half(float* out, const float* in1, const float* in2, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Out-of-bounds READ: change "<" to "<="
        out[idx] = in1[idx] * in2[idx];
    }
}

extern "C" __global__ void kernel_entry(float* out, const float* in1, const float* in2, int size) {
    multiply_half(out, in1, in2, size);
}
