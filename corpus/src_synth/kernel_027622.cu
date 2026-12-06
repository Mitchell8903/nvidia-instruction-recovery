// task: ALF coefficient derivation using least squares (cooperative groups)
// injection_type: safe

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#define GROUP_SIZE 32

__device__ float dot_product(int n, const float* x, const float* y) {
    int tid = threadIdx.x;
    int i = tid + blockIdx.x * blockDim.x;
    float sum = 0.0f;

    while (i < n) {
        sum += x[i] * y[i];
        i += blockDim.x * gridDim.x;
    }

    __shared__ float shared_sum[GROUP_SIZE];
    if (tid < GROUP_SIZE) {
        shared_sum[tid] = sum;
    }
    __syncthreads();

    for (int s = GROUP_SIZE / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    return tid == 0 ? shared_sum[0] : 0.0f;
}

__device__ float norm(int n, const float* x) {
    int tid = threadIdx.x;
    int i = tid + blockIdx.x * blockDim.x;
    float sum = 0.0f;

    while (i < n) {
        sum += x[i] * x[i];
        i += blockDim.x * gridDim.x;
    }

    __shared__ float shared_sum[GROUP_SIZE];
    if (tid < GROUP_SIZE) {
        shared_sum[tid] = sum;
    }
    __syncthreads();

    for (int s = GROUP_SIZE / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    return tid == 0 ? sqrtf(shared_sum[0]) : 0.0f;
}

extern "C" __global__ void kernel_entry(int n, const float* x, const float* y, float* output) {
    int tid = threadIdx.x;
    float sum_numerator = 0.0f;
    float sum_denominator = 0.0f;

    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        sum_numerator += x[i] * y[i];
        sum_denominator += x[i] * x[i];
    }

    __shared__ float shared_sum_numerator[GROUP_SIZE];
    __shared__ float shared_sum_denominator[GROUP_SIZE];

    if (tid < GROUP_SIZE) {
        shared_sum_numerator[tid] = 0.0f;
        shared_sum_denominator[tid] = 0.0f;
    }
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        atomicAdd(&shared_sum_numerator[(i / GROUP_SIZE) % GROUP_SIZE], x[i] * y[i]);
        atomicAdd(&shared_sum_denominator[(i / GROUP_SIZE) % GROUP_SIZE], x[i] * x[i]);
    }
    __syncthreads();

    for (int s = GROUP_SIZE / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_sum_numerator[tid] += shared_sum_numerator[tid + s];
            shared_sum_denominator[tid] += shared_sum_denominator[tid + s];
        }
        __syncthreads();
    }

    float numerator = tid == 0 ? shared_sum_numerator[0] : 0.0f;
    float denominator = tid == 0 ? shared_sum_denominator[0] : 0.0f;

    if (denominator != 0.0f) {
        output[blockIdx.x] = numerator / denominator;
    } else {
        output[blockIdx.x] = 0.0f;
    }
}
