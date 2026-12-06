// task: Calculate log-posterior for parameters of a Bayesian deep Gaussian process (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p - pointer to input data, n - number of data points, m - number of parameters
// bounds: n > 0, m > 0, p is aligned to 16 bytes
// launch: grid-stride loop over all data points

__device__ float log_posterior(const float* p, int n, int m) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // Example operation: sum of squares
        sum += p[i] * p[i];
    }
    return sum / n;
}

extern "C" __global__ void kernel_entry(const float* p, int n, int m, float* result) {
    float local_result = log_posterior(p, n, m);
    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Reduce to shared memory
    if (tid < blockDim.x / 2) {
        shared_sum[tid] = local_result;  // Removed atomicAdd/atomicExch/atomicCAS
        __syncthreads();
        for (int s = blockDim.x / 4; s > 0; s >>= 1) {
            if (tid < s) shared_sum[tid] += shared_sum[tid + s];
            __syncthreads();
        }
    }

    // Write result to global memory
    if (tid == 0) {
        result[blockIdx.x] = shared_sum[0];  // Removed if (threadIdx.x == 0)
    }
}
