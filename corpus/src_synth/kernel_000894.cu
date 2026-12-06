// task: Clamp activation (y = clamp(x, min_val, max_val)), float32.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float fclamp(float x, float min_val, float max_val) {
    return fmaxf(fminf(x, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float *out, const float *in, float min_val, float max_val, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        out[idx] = fclamp(in[idx], min_val, max_val);
    }
}
