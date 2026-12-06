// task: Compute element-wise sign function (sign(x)) for float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: none, x is not modified
// launch: N = gridDim.x * blockDim.x elements processed

__device__ float sign(float f) {
    return (f > 0.0f) ? 1.0f : ((f < 0.0f) ? -1.0f : 0.0f);
}

extern "C" __global__ void kernel_entry(const float* x, float* y, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        y[idx] = sign(x[idx]);
    }
}
