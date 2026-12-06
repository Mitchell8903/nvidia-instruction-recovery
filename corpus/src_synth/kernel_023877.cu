// task: Find root of an implicit float function using Newton-Raphson with numerical differentiation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f - pointer to the function (float f(float x))
//         dfdx - pointer to the derivative function (float dfdx(float x))
//         x0 - initial guess for the root
//         tol - tolerance for convergence
//         max_iter - maximum number of iterations
// bounds: f and dfdx are well-behaved and non-zero at the initial guess
// launch: grid-stride loop with 1 thread per block, block size must be >0
extern "C" __global__ void kernel_entry(float* f, float* dfdx, float x0, float tol, int max_iter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        float x = x0;
        for (int i = 0; i < max_iter; ++i) {
            float fx = f[i];
            float dfx = dfdx[i];
            float x_new = x - fx / dfx;
            if (fabs(x_new - x) < tol) {
                break;
            }
            x = x_new;
        }
        f[idx + 1] = x;  // Out-of-bounds write: store the result one past the allocated range
    }
}
