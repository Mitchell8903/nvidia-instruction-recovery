// task: Compute descriptor statistics (float descriptors, mean and std dev)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_descs: float* - input descriptors, n_descs: int - number of descriptors, mean: float* - output mean, std_dev: float* - output standard deviation
// bounds: n_descs > 0
// launch: grid-stride loop over descriptors

__device__ float compute_mean(float *descs, int n_descs) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_descs; i += blockDim.x) {
        sum += descs[i];
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    return s_sum[0] / n_descs;
}

__device__ float compute_std_dev(float *descs, int n_descs, float mean) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_descs; i += blockDim.x) {
        float diff = descs[i] - mean;
        sum += diff * diff;
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    return sqrt(s_sum[0] / n_descs);
}

extern "C" __global__ void kernel_entry(float *d_descs, int n_descs, float *mean, float *std_dev) {
    __shared__ float shared_mean, shared_std_dev;
    shared_mean = compute_mean(d_descs + blockIdx.x * blockDim.x, min(blockDim.x, n_descs - blockIdx.x * blockDim.x));
    shared_std_dev = compute_std_dev(d_descs + blockIdx.x * blockDim.x, min(blockDim.x, n_descs - blockIdx.x * blockDim.x), shared_mean);
    __syncthreads();
    mean[blockIdx.x] = shared_mean;  // Removed if (threadIdx.x == 0) guard
    std_dev[blockIdx.x] = shared_std_dev;  // Removed if (threadIdx.x == 0) guard
}
