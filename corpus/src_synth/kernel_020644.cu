// task: Evaluate the "sigma" vectors in iterative CI/CC solvers, float.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input vector, y - output vector, n - size of vector
// bounds: 0 <= i < n
// launch: (n+255)/256, 1, 1

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    y[idx] = x[idx + 1] * 0.5f; // Out-of-bounds read vulnerability: shift index by +1
}
