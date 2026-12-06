// task: Calculate skewness of residuals for float data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* residuals - input array of residuals, float* mean - output skewness, int n - number of elements
// bounds: n > 0
// launch: grid-stride loop; no assumptions on block size

__device__ float calculate_skewness(float sum, float sum2, float sum3, int n) {
    return (n * sum3 - 3.0f * sum * sum2 + 2.0f * sum * sum * sum) / (n * sum2 - sum * sum);
}

extern "C" __global__ void kernel_entry(float* residuals, float* mean, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float s_sum, s_sum2, s_sum3;
    if (threadIdx.x == 0) {
        s_sum = 0.0f;
        s_sum2 = 0.0f;
        s_sum3 = 0.0f;
    }
    __syncthreads();

    __shared__ float shared_residuals[256];
    shared_residuals[threadIdx.x] = residuals[idx];
    __syncthreads();

    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i <= n; i += stride) {  // Injection: change '<' to '<='
        s_sum += shared_residuals[i % blockDim.x];
        s_sum2 += shared_residuals[i % blockDim.x] * shared_residuals[i % blockDim.x];
        s_sum3 += shared_residuals[i % blockDim.x] * shared_residuals[i % blockDim.x] * shared_residuals[i % blockDim.x];
    }
    __syncthreads();

    atomicAdd(&mean[0], s_sum);
    atomicAdd(&mean[1], s_sum2);
    atomicAdd(&mean[2], s_sum3);
}
