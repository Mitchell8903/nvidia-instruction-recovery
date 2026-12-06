// task: Compute exponential for an array (exp(x), float, `__expf`).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change to out-of-bounds read
        y[idx] = __expf(x[idx]);
    }
}
