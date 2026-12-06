// task: Compute FWI misfit function (L2 norm of residuals), double precision, reduction
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* __restrict__ model,
                                          const double* __restrict__ data,
                                          const double* __restrict__ predicted,
                                          int n_model,
                                          int n_data) {
    extern __shared__ double partial_sum[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_data) return;

    double residual = data[idx] - predicted[idx];
    partial_sum[threadIdx.x] = residual * residual;

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        // Removed __syncthreads() here
        if (threadIdx.x < s) {
            partial_sum[threadIdx.x] += partial_sum[threadIdx.x + s];
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(model, partial_sum[0]);
    }
}
