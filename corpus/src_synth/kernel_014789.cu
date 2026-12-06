// task: Generate exponential float numbers (inverse transform) with a custom lambda parameter per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input values (float*), n: number of elements (int), lambda: lambda parameter for each thread (const float*)
// bounds: n > 0, lambda != 0.0f
// launch: grid-stride loop, single block

__device__ float exp_inverse(float x, float lambda) {
    return log(x) / lambda;
}

extern "C" __global__ void kernel_entry(const float* x, float* output, const float* lambda, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected out-of-bounds READ here
        output[idx] = exp_inverse(x[idx], lambda[idx]);
    }
}
