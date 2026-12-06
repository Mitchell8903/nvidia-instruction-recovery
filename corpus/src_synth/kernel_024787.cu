// task: Perform Box-Cox transformation for input features (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input features array of size N
// bounds: N > 0, elements in x are non-negative
// launch: minimum block size of 128

__device__ float powf_safe(float x, float y) {
    if (x == 0.0f) return 0.0f;
    return powf(x, y);
}

extern "C" __global__ void kernel_entry(float* x, int N, float lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    //if (idx >= N) return; // Remove the bounds guard

    if (lambda == 0.0f) {
        x[idx] = logf(x[idx]);
    } else {
        x[idx] = powf_safe(x[idx], lambda) - 1.0f / lambda;
    }
}
