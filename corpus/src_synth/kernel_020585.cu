// task: Compute Boys function derivatives up to first order for gradient calculations, double precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double boys_function(double x) {
    const int max_iter = 100;
    double result = 0.0;
    for (int k = 0; k <= max_iter; ++k) {
        double term = pow(-x * x / 4.0, k) / (tgamma(k + 1.5));
        result += term;
    }
    return result;
}

__device__ double boys_function_derivative(double x) {
    const int max_iter = 100;
    double derivative = 0.0;
    for (int k = 0; k <= max_iter; ++k) {
        double term = pow(-x * x / 4.0, k) * (2.0 * k + 1.5) / (tgamma(k + 2.5));
        derivative += term;
    }
    return derivative;
}

extern "C" __global__ void kernel_entry(double* output, const double* input, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double x = input[i];
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    double result = boys_function_derivative(x);
    output[i] = result;
}
