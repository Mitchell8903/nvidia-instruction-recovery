// task: Update a running mean and variance (double) for a stream of data using Welford's algorithm per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: pointer to input data, n: number of elements, mean_out: pointer to output mean, var_out: pointer to output variance
// bounds: data is not empty (n > 0), data and mean_out, var_out are valid pointers
// launch: at least one block with sufficient threads equal to n

extern "C" __global__ void kernel_entry(double *data, int n, double *mean_out, double *var_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double mean_shared[256];
    __shared__ double var_shared[256];

    mean_shared[threadIdx.x] = data[idx];
    var_shared[threadIdx.x] = 0.0;
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    for (long long i = blockDim.x; i < n; i += blockDim.x) {
        if (idx + i >= n) break;
        double delta = data[idx + i] - mean_shared[0];
        mean_shared[0] += delta / (n - 1);
        var_shared[0] += delta * (data[idx + i] - mean_shared[0]);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            double delta = mean_shared[threadIdx.x + s] - mean_shared[0];
            mean_shared[0] += delta;
            var_shared[0] += delta * (mean_shared[threadIdx.x + s] - mean_shared[0]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(mean_out, mean_shared[0]);
        atomicAdd(var_out, var_shared[0]);
    }
}
