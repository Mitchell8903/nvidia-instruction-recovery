// task: Generate exponential floats (lambda) using inverse transform per thread.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float exp_inverse_transform(float u) {
    return -log(1.0f - u);
}

extern "C" __global__ void kernel_entry(char *output, int *uniforms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= uniforms[0]) { // Change '<' to '<='
        float u = __ldg(&uniforms[idx]);
        output[idx] = static_cast<char>(exp_inverse_transform(u));
    }
}
