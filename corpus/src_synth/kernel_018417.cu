// task: ELU activation (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float elu(float x) {
    return x > 0 ? x : expf(x) - 1;
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float val = data[idx];
    data[idx] = elu(val);
}
