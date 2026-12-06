// task: Softplus activation (y = log(1+exp(x))), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input data of type float
// bounds: none, grid-stride loop assumed
// launch: 1D grid-stride loop with N elements

__device__ __forceinline__ float softplus(float x) {
    return logf(1.0f + expf(x));
}

extern "C" __global__ void kernel_entry(const float* x, float* y, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= static_cast<long long>(N)) { // Injected out-of-bounds write
        y[i] = softplus(x[i]);
    }
}
