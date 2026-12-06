// task: Fused element-wise multiply, add, and exponentiation (y = exp(A*x + B)) for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - float pointer, x - float pointer, B - float pointer, y - float pointer, n - int
// bounds: n > 0
// launch: grid-stride loop, linear index i within [0, n)
extern "C" __global__ void kernel_entry(float* A, float* x, float* B, float* y, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    // if (i >= n) return;  // Removed the bounds check

    float ax_b = A[i] * x[i] + B[i];
    y[i + 1] = expf(ax_b);  // Shifted write index by +1
}
