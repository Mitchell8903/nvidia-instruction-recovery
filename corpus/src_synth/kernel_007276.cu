// task: Perform tridiagonal matrix solver (TDMA) for 1D implicit scheme (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: lower diagonal, b: main diagonal, c: upper diagonal, d: right-hand side, n: size of system
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* a, float* b, float* c, float* d, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Forward sweep
    for (int i = 1; i <= n; ++i) {  // Modify: change < to <=
        float factor = a[i - 1] / b[i - 1];
        __syncthreads();
        b[i] -= factor * c[i - 1];  // Modify: change i to i + 1
        d[i] -= factor * d[i - 1];  // Modify: change i to i + 1
    }

    // Backward sweep
    for (int i = n - 2; i >= 0; --i) {
        float factor = a[i] / b[i];
        __syncthreads();
        d[i] -= factor * d[i + 1];
    }

    // Solution
    b[n - 1] = 1.0f / b[n - 1];
    d[n - 1] *= b[n - 1];
    for (int i = n - 2; i >= 0; --i) {
        d[i] -= c[i] * d[i + 1];
        d[i] *= b[i];
    }
}
