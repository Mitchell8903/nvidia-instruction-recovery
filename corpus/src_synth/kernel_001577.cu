// task: Layer normalization backward pass for half precision (input gradients)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* grad_out,
    float* mean,
    float* variance,
    float* inv_var,
    float* x,
    float eps,
    int n,
    int d) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n * d) return;

    __shared__ float shared_mean[256];
    __shared__ float shared_var[256];

    float sum_out = 0.0f;
    float sum_out_sq = 0.0f;

    for (int i = idx; i < n * d; i += blockDim.x) {
        int row = i / d;
        int col = i % d;
        float grad_x = ((grad_out[i] - mean[row]) * inv_var[row]);
        sum_out += grad_x;
        sum_out_sq += grad_x * grad_x;
    }

    // Remove __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum_out += __shfl_xor_sync(0xFFFFFFFF, sum_out, s);
            sum_out_sq += __shfl_xor_sync(0xFFFFFFFF, sum_out_sq, s);
        }
    }

    // Move __syncthreads() before the write
    __syncthreads();

    if (tid == 0) {
        shared_mean[blockIdx.x] = sum_out / n;
        shared_var[blockIdx.x] = sum_out_sq / n - shared_mean[blockIdx.x] * shared_mean[blockIdx.x];
    }

    __shared__ float shared_grad_x[256];

    for (int i = idx; i < n * d; i += blockDim.x) {
        int row = i / d;
        int col = i % d;
        float grad_x = ((grad_out[i] - mean[row]) * inv_var[row]);
        shared_grad_x[tid] = (shared_mean[blockIdx.x] + (grad_x - shared_mean[blockIdx.x]) * d * shared_var[blockIdx.x]);
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_grad_x[tid] += __shfl_xor_sync(0xFFFFFFFF, shared_grad_x[tid + s], s);
            }
            __syncthreads();
        }

        if (tid == 0) {
            grad_out[i] = shared_grad_x[0];
        }
    }
}
