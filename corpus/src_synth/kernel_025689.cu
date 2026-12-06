// task: Compute the derivative of a hard tanh activation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input data, out: output data, size: number of elements
// bounds: size > 0, in and out are non-overlapping pointers to float arrays
// launch: grid-stride loop, linear memory access

__device__ float hard_tanh_derivative(float x) {
    return (x >= -1.0f && x <= 1.0f) ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(size)) { // Out-of-bounds write
        out[idx] = hard_tanh_derivative(in[idx]);
    }
}
