// task: Hard Swish activation, half precision.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float hardswish(float x) {
    return fminf(fmaxf(x * 0.5f + 0.25f, 0.0f), x);
}

extern "C" __global__ void kernel_entry(char* input, char* output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    if (idx <= static_cast<long long>(n)) {  // Introduce out-of-bounds write by weakening the guard

        float val = *reinterpret_cast<float*>(input + idx * sizeof(float));
        val = hardswish(val);
        *reinterpret_cast<float*>(output + idx * sizeof(float) + 4) = val;  // Shift the write index by +1
    }
}
