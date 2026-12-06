// task: Compute log-prior for survival model parameters (double, Normal)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double normal_pdf(double x, double mean, double std_dev) {
    return (1.0 / (std_dev * sqrt(2.0 * M_PI))) * exp(-0.5 * pow((x - mean) / std_dev, 2.0));
}

extern "C" __global__ void kernel_entry(double* data, double* params, double* log_prior, int data_size, int num_params) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= data_size) return;

    for (int i = 0; i < num_params / 2; ++i) {
        __syncthreads();
        double mean = params[i];
        double std_dev = params[num_params / 2 + i];
        log_prior[idx] += normal_pdf(data[idx], mean, std_dev);
    }
}
