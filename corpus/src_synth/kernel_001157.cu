// task: ReLU6 activation (y = min(max(0, x), 6)), float32, in-place.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float relu6(float x) {
    return fminf(fmaxf(0, x), 6);
}

extern "C" __global__ void kernel_entry(float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        input[idx] = relu6(input[idx]);
    }
}
