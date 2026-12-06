// task: Compute log-prior for quantile regression parameters (double, Normal)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - double array of input values
// bounds: N > 0, x indices in [0, N-1]
// launch: grid stride loop, N = blockDim.x * blockIdx.x + threadIdx.x

__device__ double log_normal_pdf(double x, double mean, double std_dev) {
    return -0.5 * ((x - mean) / std_dev) * ((x - mean) / std_dev) - 0.5 * log(2 * M_PI) - log(std_dev);
}

extern "C" __global__ void kernel_entry(double* x, int N, double mean, double std_dev, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    __shared__ double shared_x[256];
    shared_x[threadIdx.x] = x[idx];
    __syncthreads();

    double log_pdf = log_normal_pdf(shared_x[threadIdx.x], mean, std_dev);
    if (threadIdx.x % 2 == 0) {
        atomicAdd(result, log_pdf);
    }
}
