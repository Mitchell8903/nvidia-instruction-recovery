// task: Bisection method for float, input function evaluated via a lookup table in constant memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0 - lower bound of search interval
//         x1 - upper bound of search interval
//         tol - tolerance for convergence
//         niter - maximum number of iterations
// bounds: 0 <= niter < INT_MAX
// launch: grid-stride loop, each block processes a unique interval [x0, x1]

__constant__ float lut[256]; // lookup table for function evaluations

__device__ float evaluate(float x) {
    int idx = __float2int_rn(x * 255.99f);
    if (idx < 0 || idx >= 256) return -1.0f; // out of bounds
    return lut[idx];
}

extern "C" __global__ void kernel_entry(float x0, float x1, float tol, int niter, float *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= niter) return;

    float a = x0;
    float b = x1;
    float fa = evaluate(a);
    float fb = evaluate(b);

    if (fa == -1.0f || fb == -1.0f || fa * fb >= 0.0f) {
        result[i] = -1.0f; // invalid interval or no sign change
        return;
    }

    for (int j = 0; j < niter; ++j) {
        float c = (a + b) / 2.0f;
        float fc = evaluate(c); // Potential out-of-bounds read here

        if (fc == -1.0f) break;

        if (fabs(fc) < tol || fabs(b - a) < tol) {
            *result = c;
            return;
        }

        if (fa * fc < 0.0f) {
            b = c;
            fb = fc;
        } else {
            a = c;
            fa = fc;
        }
    }

    result[i] = -1.0f; // did not converge
}
