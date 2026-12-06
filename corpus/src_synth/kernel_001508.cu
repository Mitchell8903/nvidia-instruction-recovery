// task: Compute gradient for Layer Normalization input (d_input) for float32.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_input, float* d_grad_output, float* d_gamma, float* d_beta, float* d_mean, float* d_variance, int n, int m) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    __shared__ float s_mean[128];
    __shared__ float s_variance[128];

    float sum = 0.0f;
    for (int i = 0; i < m; ++i) {
        const int offset = idx * m + i;
        sum += d_input[offset];
    }
    s_mean[threadIdx.x] = sum;

    __syncthreads();

    if (threadIdx.x == 0) {
        float total_sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            total_sum += s_mean[i];
        }
        d_mean[blockIdx.x] = total_sum / static_cast<float>(m);
    }

    __syncthreads();

    sum = 0.0f;
    for (int i = 0; i < m; ++i) {
        const int offset = idx * m + i;
        float diff = d_input[offset] - d_mean[blockIdx.x];
        sum += diff * diff;
    }
    s_variance[threadIdx.x] = sum;

    __syncthreads();

    if (threadIdx.x == 0) {
        float total_sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            total_sum += s_variance[i];
        }
        d_variance[blockIdx.x] = total_sum / static_cast<float>(m);
    }

    __syncthreads();

    const float epsilon = 1e-5f;
    const float var_inv_sqrt = rsqrt(d_variance[blockIdx.x] + epsilon);

    for (int i = 0; i < m; ++i) {
        const int offset = idx * m + i;
        float diff = d_input[offset] - d_mean[blockIdx.x];
        d_grad_output[offset] = d_gamma[blockIdx.x] * var_inv_sqrt * diff;
    }
}
