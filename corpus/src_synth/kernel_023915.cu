// task: Bisection method for half-precision, using shared memory for function values
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0 - lower bound, x1 - upper bound, f_x0 - function value at x0, f_x1 - function value at x1, tol - tolerance
// bounds: x0 < x1, f_x0 * f_x1 < 0 (different signs), tol > 0
// launch: grid-stride loop over one block

extern "C" __global__ void kernel_entry(float* x0, float* x1, float* f_x0, float* f_x1, float* tol, int* count) {
    extern __shared__ float shared_f[];

    const int idx = threadIdx.x;
    if (idx < blockDim.x) {
        shared_f[idx] = (*f_x0 + *f_x1) / 2.0f; // Calculate midpoint function value
        __syncthreads();
    }

    while (abs(*x1 - *x0) > *tol && idx == 0) { // Only one thread needs to check and update
        float mid = (*x0 + *x1) / 2.0f;
        float f_mid;

        if (shared_f[idx] < 0) {
            *x0 = mid;
            shared_f[idx + 1] = *f_x0; // Update function value for x0 to midpoint's
        } else {
            *x1 = mid;
            shared_f[idx + 1] = *f_x1; // Update function value for x1 to midpoint's
        }

        __syncthreads();
    }

    if (idx == 0) {
        *count = (*x1 - *x0) / *tol; // Number of iterations needed to reach tolerance
    }
}
