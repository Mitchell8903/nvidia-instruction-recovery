// task: False Position for double, where initial interval is derived from a lookup table
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a: lower bound of the interval, b: upper bound of the interval, f: function pointer, tolerance: convergence tolerance, max_iter: maximum number of iterations
// bounds: a < b, f(a) * f(b) < 0, tolerance > 0, max_iter > 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(double* a, double* b, double (*f)(double), double tolerance, int max_iter, double* result) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 1) {
        return; // False Position requires at least two points
    }

    __shared__ double s_a, s_b, s_c, s_fa, s_fb, s_fc;

    if (threadIdx.x == 0) {
        s_a = *a;
        s_b = *b;
        s_fa = f(s_a);
        s_fb = f(s_b);

        // Bounds check
        if (s_fa * s_fb >= 0) {
            *result = NAN; // Invalid interval
            return;
        }

        // False Position iteration
        for (int iter = 0; iter < max_iter; ++iter) {
            s_c = s_a - (s_a - s_b) * s_fa / (s_fa - s_fb);
            s_fc = f(s_c);

            if (abs(s_fc) <= tolerance) {
                *result = s_c;
                return;
            }

            if (s_fa * s_fc < 0) {
                s_b = s_c;
                s_fb = s_fc;
            } else {
                s_a = s_c;
                s_fa = s_fc;
            }
        }

        *result = s_c; // Last approximation
    }

    // Remove this __syncthreads()
}
