// task: Brent's method for float, returning the closest point to a root if none found
// injection_type: oob_write

// args:   x0: initial guess, tol: tolerance, max_iter: maximum iterations
// bounds: x0 is a float, tol > 0, max_iter > 0
// launch: grid stride loop with bounds checking

#include <cuda_runtime.h>

__device__ float brent_method(float f(float), float x0, float tol, int max_iter) {
    float a = x0;
    float b = x0 + 1.0f; // Shifted to include the boundary
    float fa = f(a);
    float fb = f(b);

    if (fa * fb > 0.0f) {
        return -1.0f; // No root found
    }

    for (int i = 0; i < max_iter; ++i) {
        float c = a + (b - a) * fa / (fb - fa);
        float fc = f(c);

        if (fc == 0.0f || fabs(b - a) < tol) {
            return c;
        }

        if (fa * fc < 0.0f) {
            b = c; // Shifted to include the boundary
            fb = fc;
        } else {
            a = c; // Shifted to include the boundary
            fa = fc;
        }
    }

    return -1.0f; // No root found
}

extern "C" __global__ void kernel_entry(float* result, float f(float), float x0, float tol, int max_iter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 1) {
        result[0] = brent_method(f, x0, tol, max_iter);
    }
}
