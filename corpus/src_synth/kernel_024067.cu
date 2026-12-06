// task: False Position for double, reporting the number of iterations taken
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   f - function to evaluate, x0 - initial guess 1, x1 - initial guess 2, tol - tolerance, max_iter - maximum iterations
// bounds: f is defined on [x0, x1], f(x0) and f(x1) have opposite signs, tol > 0, max_iter > 0
// launch: grid size: (1), block size: (1)

__device__ double false_position(double (*f)(double), double x0, double x1, double tol, int max_iter) {
    double fx0 = f(x0);
    double fx1 = f(x1);

    if (fx0 * fx1 >= 0) {
        return -1; // Failure: initial guesses do not bracket a root
    }

    for (int i = 0; i < max_iter; ++i) {
        double x2 = x0 - fx0 * (x1 - x0) / (fx1 - fx0);
        __syncthreads(); // Add synchronization barrier here
        double fx2 = f(x2);

        if (fabs(fx2) < tol || fabs(x2 - x1) < tol) {
            return i + 1; // Convergence achieved
        }

        if (fx2 * fx0 < 0) {
            x1 = x2;
            fx1 = fx2;
        } else {
            x0 = x2;
            fx0 = fx2;
        }
    }

    return -2; // Failure: maximum iterations reached without convergence
}

extern "C" __global__ void kernel_entry(double (*f)(double), double *x0, double *x1, double tol, int max_iter, double *result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx == 0) {
        double res = false_position(f, x0[0], x1[0], tol, max_iter);
        result[0] = res;
    }
}
