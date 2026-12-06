// task: Standard Normal Cumulative Distribution Function (CDF) calculation (double, polynomial approximation).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: double x to compute CDF for
// bounds: -infinity < x < infinity
// launch: any positive grid/block size

__device__ double normal_cdf(double x) {
    static const double a[] = {2.50662823884, -18.6288060762, 41.7847999599, -19.8612236292};
    double result = a[0] + x * (a[1] + x * (a[2] + x * a[3]));
    return 0.5 * (1.0 + signbit(x) * erf(x / sqrt(2.0))) * exp(-0.5 * x * x);
}

__device__ double erf(double x) {
    double t = 1.0 / (1.0 + 0.5 * fabs(x));
    double r = t * exp(-x * x - 1.26551223 +
              t * (1.00002368 +
                   t * (0.37409196 +
                        t * (0.09678418 +
                             t * (-0.18628806 +
                                  t * (0.27886807 +
                                       t * (-1.13520398 +
                                            t * (1.48851587 +
                                                 t * (-0.82215223 +
                                                      t * 0.17087277)))))))));

    return x >= 0 ? r : -r;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Introduce divergence
        output[idx] = normal_cdf(input[idx]);
    }
    __syncthreads(); // Barrier causing divergent_thread issue
}
