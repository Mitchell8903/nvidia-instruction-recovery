// task: Convert floating-point actions to discrete integer actions (float, int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input float array, out: output integer array, len: length of arrays
// bounds: 0 <= len < 1 << 31, in[i] and out[i] are valid for all i in [0, len)
// launch: grid-stride loop, one thread per element

__device__ int clamp(float value) {
    if (value < 0.0f) return 0;
    if (value > 255.0f) return 255;
    return static_cast<int>(value);
}

extern "C" __global__ void kernel_entry(float* in, int* out, long long len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        out[idx] = clamp(in[idx]);
    }
}
