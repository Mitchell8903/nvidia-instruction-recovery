// task: Hard Tanh activation (y = clip(x, min_val, max_val)), float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input values, y - output values, min_val - minimum value for clipping, max_val - maximum value for clipping
// bounds: x and y must have the same dimensions, min_val <= max_val
// launch: grid-stride loop

__device__ float clamp(float val, float min_val, float max_val) {
    return fmaxf(fminf(val, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* x, float* y, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < x[0]) {
        y[idx] = clamp(x[idx], min_val, max_val);
    }
}
