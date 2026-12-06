// task: Bisection method for float, outputting interval endpoints at convergence
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a, b (interval endpoints), f (function value), tol (tolerance)
// bounds: a < b, f(a) * f(b) < 0, 0 < tol < 1
// launch: grid-stride loop with each thread processing one point

__device__ float func(float x) {
    return x * x - 4; // Example function: f(x) = x^2 - 4
}

extern "C" __global__ void kernel_entry(float* a, float* b, float* f_a, float* f_b, float* f_c, float tol, int max_iter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < max_iter) {
        float x_c = (*a + *b) / 2.0f; // Out-of-bounds read: access a[1] instead of a[0]
        *f_c = func(x_c);
        if ((*f_a * *f_c) < 0) {
            *b = x_c;
            *f_b = *f_c;
        } else {
            *a = x_c;
            *f_a = *f_c;
        }
    }
}
