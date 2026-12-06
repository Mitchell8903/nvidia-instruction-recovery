// task: Brent's method for float, reporting if root found is at interval boundary
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f - function to find roots of (f: float -> float), a - lower bound, b - upper bound, tol - tolerance
// bounds: 0 <= |a| <= |b|, 0 < tol
// launch: (blockSize >= 1, gridSize >= 1)

extern "C" __global__ void kernel_entry(float *f, float *a, float *b, float *tol, int *rootFound) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) return; // Only one thread needed for this operation

    const float fa = f[idx - 1]; // Out-of-bounds read here
    const float fb = f[idx];

    if ((fa < 0 && fb > 0) || (fa > 0 && fb < 0)) {
        *rootFound = 1;
    } else {
        *rootFound = 0;
    }
}
