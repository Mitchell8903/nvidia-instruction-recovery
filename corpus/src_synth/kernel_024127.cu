// task: Ridders' method for double, storing the best root estimate so far
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <math.h>

// args:   x0: initial guess, x1: next guess, fx0: f(x0), fx1: f(x1), tol: tolerance, max_iter: maximum iterations, root: output root estimate
// bounds: x0 and x1 must be close enough to each other for the method to work; fx0 and fx1 must have opposite signs; tol > 0; max_iter >= 1
// launch: Each thread computes a single iteration of Ridders' method starting with its own initial guesses

extern "C" __global__ void kernel_entry(double *x0, double *x1, double *fx0, double *fx1, double *tol, int *max_iter, double *root) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double x2, fx2;
    double h, a, b, fa, fb, c, fc, s;
    int iter;

    for (iter = 0; iter < max_iter[idx]; ++iter) {
        h = x1[idx] - x0[idx];
        a = fx0[idx] / h;
        b = fx1[idx] / h;
        c = (b - a) / 2.0;
        fa = a * a * c + fx0[idx];
        fb = b * b * c + fx1[idx];
        s = sqrt(fa * fb);
        if (s == 0.0) break;

        x2 = x0[idx] - a * a * c / (b - a + s);
        fx2 = fa * a * a / (b - a + s);

        if (fabs(fx2) < fabs(fx0[idx]) && fabs(fx2) < fabs(fx1[idx])) {
            x0[idx] = x1[idx];
            fx0[idx] = fx1[idx];
            x1[idx] = x2;
            fx1[idx] = fx2;
        } else {
            if (fabs(fx0[idx]) > fabs(fx1[idx])) {
                x0[idx] = x2;
                fx0[idx] = fx2;
            }
        }

        if (fabs(x1[idx] - x0[idx]) < tol[idx]) break;
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
    root[idx] = (x0[idx] + x1[idx]) / 2.0;
}
