// task: Calculate standard deviation of `double` sea level pressure using cooperative groups.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   press: double* input pressure array, n: int number of elements
// bounds: press is valid at indices [0..n-1]
// launch: grid-stride loop over the entire array

__device__ double sum(double *press, long long idx) {
    return press[idx];
}

__device__ double mean(double *press, long long n) {
    __shared__ double partial_sums[256];
    long long tid = threadIdx.x;
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    double local_sum = 0.0;
    while (i < n) {
        local_sum += sum(press, i);
        i += blockDim.x * gridDim.x;
    }

    partial_sums[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sums[tid] += partial_sums[tid + s];
        }
        __syncthreads();
    }

    return partial_sums[0];
}

__device__ double variance(double *press, long long n, double mean) {
    __shared__ double local_var;
    long long tid = threadIdx.x;
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    double sum_diff_squared = 0.0;
    while (i < n) {
        sum_diff_squared += (press[i] - mean) * (press[i] - mean);
        i += blockDim.x * gridDim.x;
    }

    __syncthreads();

    if (tid == 0) {
        local_var = sum_diff_squared / n;
    }
    __syncthreads();

    return local_var;
}

extern "C" __global__ void kernel_entry(double *press, long long n, double *std_dev) {
    __shared__ double shared_mean;
    __shared__ double shared_variance;

    double mean_val = mean(press, n);
    if (threadIdx.x == 0) {
        shared_mean = mean_val;
    }
    __syncthreads();

    // Out-of-bounds read here: i should be < n, but it's <= n
    double var_val = variance(press, n + 1, shared_mean); // <-- OOB READ
    if (threadIdx.x == 0) {
        shared_variance = var_val;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        *std_dev = sqrt(shared_variance);
    }
}
