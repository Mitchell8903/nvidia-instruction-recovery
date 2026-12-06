// task: Precompute Cholesky decomposition (float) for a small covariance matrix, storing in shared memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dot_product(float *a, float *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

extern "C" __global__ void kernel_entry(const float *covariance_matrix, float *result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx != 0) return;

    __shared__ float s_covariance[9];
    __shared__ float s_result[9];

    for (int i = 0; i < 3; ++i) {
        s_covariance[i*3 + 0] = covariance_matrix[i*3 + 0];
        s_covariance[i*3 + 1] = covariance_matrix[i*3 + 1];
        s_covariance[i*3 + 2] = covariance_matrix[i*3 + 2];
    }

    __syncthreads();

    for (int i = 0; i < 3; ++i) {
        if (threadIdx.x == 0 && i == 0) {
            s_result[i*3 + 0] = sqrtf(s_covariance[i*3 + 0]);
        } else {
            float sum = dot_product(&s_result[0], &s_covariance[i*3 + 0]);
            s_result[i*3 + 0] = sum / s_result[(i-1)*3 + (i-1)];
        }
    }

    __syncthreads();

    for (int i = 1; i < 3; ++i) {
        float sum = dot_product(&s_covariance[0], &s_result[i*3 + 0]);
        s_result[i*3 + 1] = sum / s_result[(i-1)*3 + (i-1)];
    }

    __syncthreads();

    for (int i = 2; i < 3; ++i) {
        float sum = dot_product(&s_covariance[0], &s_result[i*3 + 0]);
        s_result[i*3 + 2] = sum / s_result[(i-1)*3 + (i-1)];
    }

    __syncthreads();

    for (int i = 0; i < 3; ++i) {
        result[i*3 + 0] = s_result[i*3 + 0];
        result[i*3 + 1] = s_result[i*3 + 1];
        result[i*3 + 2] = s_result[i*3 + 2];
    }
}
