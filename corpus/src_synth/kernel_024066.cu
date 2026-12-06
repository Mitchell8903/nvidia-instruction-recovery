// task: Secant method for float, with a maximum relative error tolerance for convergence
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0 - initial guess 1, x1 - initial guess 2, f - function pointer, eps - relative error tolerance, max_iter - maximum number of iterations
// bounds: x0 and x1 should not be equal; f should not have a root between x0 and x1; eps > 0; max_iter > 0
// launch: grid size (num_blocks) x block size (threads_per_block); num_blocks * threads_per_block >= max(max(x0, x1), max(f))
extern "C" __global__ void kernel_entry(float* x0, float* x1, float (*f)(float), float eps, int max_iter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        float fx0 = f(*x0);
        float fx1 = f(*x1);
        for (int i = 0; i <= max_iter; ++i) { // Change from < to <=
            float dx = (*x1 - *x0) / (fx1 - fx0);
            float x2 = *x1 - fx1 * dx;
            if (fabsf(x2 - *x1) <= eps * fabsf(*x1)) {
                *x1 = x2;
                break;
            }
            *x0 = *x1;
            fx0 = fx1;
            *x1 = x2;
            fx1 = f(x2);
        }
    }
}
