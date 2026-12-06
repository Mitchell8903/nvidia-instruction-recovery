// task: Evaluate log-likelihood for a Bayesian federated learning model (float, aggregated likelihood)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* data - input data points
//         float* weights - weights corresponding to each data point
//         float* log_likelihoods - output log-likelihoods
// bounds: data and weights are of equal length, len > 0
// launch: grid-stride loop with shared memory for reduction

__device__ float calculate_log_likelihood(float data_point, float weight) {
    return weight * logf(data_point);
}

extern "C" __global__ void kernel_entry(const float* data, const float* weights, float* log_likelihoods, int len) {
    extern __shared__ float s_data[];
    extern __shared__ float s_weights[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        s_data[threadIdx.x] = data[idx];
        s_weights[threadIdx.x] = weights[idx];
    }
    __syncthreads();

    float local_log_likelihood = 0.0f;
    for (int i = threadIdx.x; i <= len; i += blockDim.x) { // oob_write here
        if (i >= len) break;
        local_log_likelihood += calculate_log_likelihood(s_data[i], s_weights[i]);
    }

    int stride = blockDim.x / 2;
    while (stride > 0) {
        __syncthreads();
        if (threadIdx.x < stride) {
            local_log_likelihood += s_weights[threadIdx.x + stride] * logf(s_data[threadIdx.x + stride]);
        }
        stride >>= 1;
    }

    if (threadIdx.x == 0) {
        atomicAdd(log_likelihoods, local_log_likelihood);
    }
}
