// task: Laguerre's method for float polynomial, using `__ldg` for efficient coefficient access
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0 [initial guess], n [degree of polynomial], coefficients [array of polynomial coefficients]
// bounds: n > 0, coefficients is at least n+1 elements long
// launch: grid-stride loop, varying block sizes and strides

extern "C" __global__ void kernel_entry(float *x, int n, const float *coefficients) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x0 = x[idx];
    float h = 1e-6f; // step size for numerical differentiation
    float fx = coefficients[0];
    float fpx = 0.0f;
    float fppx = 0.0f;

    for (int i = 1; i <= n; ++i) {
        fx += __ldg(coefficients + i) * pow(x0, i);
        if (i > 0) fpx += __ldg(coefficients + i) * i * pow(x0, i - 1);
    }

    for (int k = 0; k < 10; ++k) {
        float delta = fx / fpx;
        x[idx] -= delta;

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

        fx = coefficients[0];
        fpx = 0.0f;

        for (int i = 1; i <= n; ++i) {
            fx += __ldg(coefficients + i) * pow(x[idx], i);
            if (i > 0) fpx += __ldg(coefficients + i) * i * pow(x[idx], i - 1);
        }

        if (fabs(delta) < 1e-6f) break;
    }
}
