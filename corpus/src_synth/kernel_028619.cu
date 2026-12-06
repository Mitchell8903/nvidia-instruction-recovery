// task: Element-wise clamp of float embedding vector (out[i] = clamp(in[i], min_val, max_val))
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input embedding vector, out: output embedding vector, n: number of elements, min_val: minimum value to clamp to, max_val: maximum value to clamp to
// bounds: n > 0, in and out are valid pointers to n floats, min_val <= max_val
// launch: grid-stride loop required

__device__ float clamp(float val, float min_val, float max_val) {
    return (val < min_val) ? min_val : ((val > max_val) ? max_val : val);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int n, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    out[idx] = clamp(in[idx], min_val, max_val);
}
