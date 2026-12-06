// task: Secant method for float function storing history in global memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f: function to evaluate, df: derivative of function, x0: initial guess, x1: next guess, *history: pointer to store history, max_iter: maximum number of iterations, tolerance: convergence tolerance
// bounds: f and df are well-behaved functions, x0 != x1, history is large enough to store up to max_iter values
// launch: grid-stride loop, block size 1, multiple threads per block

__device__ float evaluate(float (*f)(float), float x) {
    return f(x);
}

__device__ float derivative(float (*df)(float), float x) {
    return df(x);
}

extern "C" __global__ void kernel_entry(float (*f)(float), float (*df)(float), float x0, float x1, float* history, int max_iter, float tolerance) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_iter) return;

    __shared__ float s_x[2];
    s_x[0] = x0;
    s_x[1] = x1;
    __syncthreads();

    for (int i = 0; i < idx + 2; ++i) { // Change the loop upper-bound to one past the end
        if (s_x[i % 2] == s_x[(i + 1) % 2]) break;

        float fx = evaluate(f, s_x[i % 2]);
        float dfx = derivative(df, s_x[i % 2]);

        if (fabs(dfx) < tolerance || fabs(fx) < tolerance) {
            history[idx] = s_x[i % 2];
            return;
        }

        s_x[(i + 2) % 2] = s_x[i % 2] - fx / dfx;
    }

    history[idx] = s_x[idx % 2];
}
