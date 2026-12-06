// task: Normal CDF calculation (double) using `__double_as_longlong` for bit manipulation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input double value to compute CDF for
// bounds: None
// launch: Grid stride loop, single thread per block
extern "C" __global__ void kernel_entry(double* result, const double* x) {
    long long int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double val = x[idx];
    double sign = val < 0.0 ? -1.0 : 1.0;
    double abs_val = fabs(val);
    double y = abs_val * sqrt(2.0 / M_PI);

    // Rational approximation of the CDF
    long long int a1 = 8.05374e-1, a2 = 4.56329e-1, a3 = 1.78766e-1;
    long long int b1 = 2.51551e-1, b2 = 3.74413e-1, b3 = 0.39696e-1;

    double r = y * (a1 + a2 * y + a3 * y * y) / (1.0 + b1 * y + b2 * y * y + b3 * y * y);

    if (sign == -1.0) {
        r = 1.0 - r;
    }

    // Removed __syncthreads() to introduce race condition
    result[idx] = sign * r; // Race happens here
}
