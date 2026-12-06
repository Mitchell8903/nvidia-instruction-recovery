// task: Calculate the mean and variance of reporter ion intensities (float, shared memory reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* intensities - input array of reporter ion intensities
// bounds: size_t count - number of elements in intensities array
// launch: gridDim.x * blockDim.x >= count

__device__ __forceinline__ float reduce_mean(float* data, int n) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    shared[tid] = (tid < n) ? data[tid] : 0.0f;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    return (tid == 0) ? shared[0] : 0.0f;
}

__device__ __forceinline__ float reduce_variance(float* data, int n, float mean) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    float diff = (tid < n) ? data[tid] - mean : 0.0f;
    shared[tid] = diff * diff;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    return (tid == 0) ? shared[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* intensities, float* mean_out, float* variance_out, size_t count) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    __shared__ float shared_mean[32];
    __shared__ float shared_variance[32];

    float local_mean = reduce_mean(intensities, count);
    float local_variance = reduce_variance(intensities, count, local_mean);

    if (tid < blockDim.x) {
        shared_mean[tid] = local_mean;
        shared_variance[tid] = local_variance;
    }

    int smem_size = blockDim.x * 2;
    while (smem_size > blockDim.x) {
        if (threadIdx.x < smem_size / 2) {
            shared_mean[threadIdx.x] += shared_mean[threadIdx.x + smem_size / 2];
            shared_variance[threadIdx.x] += shared_variance[threadIdx.x + smem_size / 2];
        }
        // Remove the syncthreads here to introduce a race condition
        // __syncthreads();
        smem_size /= 2;
    }

    if (threadIdx.x == 0) {
        mean_out[blockIdx.x] = shared_mean[0];
        variance_out[blockIdx.x] = shared_variance[0];
    }
}
