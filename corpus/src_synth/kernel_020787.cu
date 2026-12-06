// task: Scale and bias an activation (y = gamma * x + beta)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input array, gamma - scale factor, beta - bias
// bounds: x is a pointer to an array of n elements; gamma and beta are floats
// launch: grid stride loop over n elements

__device__ float safe_add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* x, float* y, float gamma, float beta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n)) { // Intentional out-of-bounds read
        y[idx] = safe_add(gamma * x[idx], beta);
    }
}
