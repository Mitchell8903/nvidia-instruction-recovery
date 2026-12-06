// task: Calculate expected portfolio value (double) by averaging terminal values over all paths.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double average(double* values, int count) {
    __shared__ double partial_sums[128];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < count) {
        partial_sums[tid] = values[i];
    } else {
        partial_sums[tid] = 0.0;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            partial_sums[tid] += partial_sums[tid + s];
        }
    }

    if (tid == 0) {
        values[blockIdx.x] = partial_sums[0] / count;
    }
}

extern "C" __global__ void kernel_entry(double* expected_portfolio_value, double* path_values, int num_paths, int steps_per_path) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_paths) {
        average(&path_values[i * steps_per_path], steps_per_path);
        __syncthreads();
        expected_portfolio_value[0] += path_values[i * steps_per_path];
    }

    if (tid == 0 && blockIdx.x == 0) {
        double total = expected_portfolio_value[0];
        int count = num_paths;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                total += expected_portfolio_value[tid + s];
            }
        }

        if (tid == 0) {
            *expected_portfolio_value = total / count;
        }
    }
}
