// task: Bisection method for double, on an interval specified by texture memory coordinates
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   [a] - lower bound of the interval
//         [b] - upper bound of the interval
//         [tol] - tolerance for convergence
// bounds: a < b, tol > 0
// launch: none

__device__ double func(double x) {
    // Placeholder function; replace with actual function to be evaluated
    return sin(x);
}

extern "C" __global__ void kernel_entry(const double* __restrict__ a_ptr,
                                      const double* __restrict__ b_ptr,
                                      const double* __restrict__ tol_ptr,
                                      double* result_ptr) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    double a = a_ptr[idx];
    double b = b_ptr[idx];
    double tol = tol_ptr[idx];

    if (a >= b || tol <= 0.0) {
        return;
    }

    while ((b - a) > tol) {
        double mid = (a + b) / 2.0;
        double f_mid = func(mid);

        if (f_mid == 0.0) {
            break;
        } else if (f_mid * func(a) < 0.0) {
            // WAW race here: multiple threads can write to the same address
            b = mid;
        } else {
            a = mid;
        }
    }

    result_ptr[idx] = (a + b) / 2.0;
}
