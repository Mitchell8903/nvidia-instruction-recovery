// task: Ridders' method for double, with custom logic for handling flat regions of the function
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: double pointer to function values, dfdx: double pointer to derivative values, x0: initial guess, tol: tolerance, maxiter: maximum iterations
// bounds: none
// launch: grid-stride loop, no shared memory, block size 1

extern "C" __global__ void kernel_entry(double* f, double* dfdx, double* x0, double tol, int maxiter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double x = x0[idx];
    double fa = f[idx];
    double da = dfdx[idx];

    for (int iter = 0; iter < maxiter; ++iter) {
        double h = fa / da;
        double x1 = x - h;
        if (x1 == x) break;

        double fb = f[int(x1)];
        double db = dfdx[int(x1)];

        double c = (fa * db - fb * da) / (da - db);
        double d = c - fa / da;
        double e = d * d + fa * db;
        if (e < 0) {
            e = -e;
            d *= -1;
        }
        double h_new = sqrt(e) - abs(d);

        x -= (h_new == 0) ? 0.01 : h_new;
        fa = f[int(x)];
        da = dfdx[int(x)];

        if (abs(fa) <= tol) break;
    }

    x0[idx] = x;
}
