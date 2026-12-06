// task: Log-Normal Probability Density Function (PDF) calculation (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - double* input values to compute PDF for
//         mu - double mean of the log-normal distribution
//         sigma - double standard deviation of the log-normal distribution
// bounds: x, mu, sigma are valid pointers
// launch: grid-stride loop over elements of x

__device__ double dexp(double x) {
    return exp(x);
}

extern "C" __global__ void kernel_entry(double* x, double mu, double sigma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) {
        return; // Bounds check
    }

    double pdf = (1 / (x[idx] * sigma * sqrt(2 * M_PI))) * dexp(-(log(x[idx]) - mu) * (log(x[idx]) - mu) / (2 * sigma * sigma));
    x[idx] = pdf;
}
