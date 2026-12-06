// task: Compute mean square fluctuation of potential energy (double, variance calculation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pe[] - input array of potential energies (double), n - number of elements
// bounds: n > 0
// launch: grid-stride loop, block size must be less than or equal to n

__device__ double mean_squared_error(double sum_pe, int n) {
    return sum_pe / n;
}

extern "C" __global__ void kernel_entry(double *pe, long long n, double *result) {
    if (blockIdx.x >= gridDim.x || blockIdx.y >= blockDim.y || blockIdx.z >= blockDim.z)
        return;

    long long linear_idx = blockIdx.x * blockDim.x + threadIdx.x;
    double sum_pe = 0.0;

    // Grid-stride loop
    for (long long i = linear_idx; i < n; i += gridDim.x * blockDim.x) {
        if (i >= n)
            break;
        sum_pe += pe[i];
    }

    __shared__ double shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum_pe;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
    }
    double final_sum = (tid == 0) ? shared_sum[0] : 0.0;
    __syncthreads();

    // Calculate mean and variance
    double mean = mean_squared_error(final_sum, n);
    double sum_diff_sq = 0.0;

    for (long long i = linear_idx; i < n; i += gridDim.x * blockDim.x) {
        if (i >= n)
            break;
        sum_diff_sq += (pe[i] - mean) * (pe[i] - mean);
    }

    __shared__ double shared_sum_diff_sq[256];
    shared_sum_diff_sq[tid] = sum_diff_sq;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            shared_sum_diff_sq[tid] += shared_sum_diff_sq[tid + s];
        __syncthreads();
    }
    double final_sum_diff_sq = (tid == 0) ? shared_sum_diff_sq[0] : 0.0;
    __syncthreads();

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    *result = mean_squared_error(final_sum_diff_sq, n);
}
