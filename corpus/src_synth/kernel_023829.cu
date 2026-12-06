// task: Newton-Raphson for float, function and derivative evaluated by a device function pointer
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   f: function to evaluate, df: derivative of f, x0: initial guess, tol: tolerance, maxIter: maximum iterations
// bounds: none, assumes f and df are well-behaved functions
// launch: grid-stride loop with positive grid/block sizes

__device__ float newtonRaphsonKernel(float (*f)(float), float (*df)(float), float x0, float tol, int maxIter) {
    float x = x0;
    for (int iter = 0; iter < maxIter; ++iter) {
        float fx = f(x);
        float dfx = df(x);
        if (fabsf(dfx) < tol) {
            break;
        }
        x -= fx / dfx;
        if (fabsf(fx) < tol) {
            break;
        }
    }
    return x;
}

extern "C" __global__ void kernel_entry(float (*f)(float), float (*df)(float), float *x0, float *result, int n, float tol, int maxIter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        result[idx] = newtonRaphsonKernel(f, df, x0[idx], tol, maxIter); // Removed the guard
    }
}
