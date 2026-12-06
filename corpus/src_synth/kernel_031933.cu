// task: Compute the standard deviation of vehicle speeds on a link (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   speeds - pointer to input array of speeds (float)
// bounds: None, assumes valid memory and size
// launch: grid-stride loop, any positive block size

__device__ float compute_variance(float *speeds, int index, int count) {
    float sum = 0.0f;
    for (int i = index; i < count; i += blockDim.x) {
        sum += speeds[i];
    }
    if (threadIdx.x == 0) { __syncthreads(); } // Introducing barrier divergence

    float mean = 0.0f;
    if (threadIdx.x == 0) {
        mean = sum / count;
    }
    __syncthreads();

    sum = 0.0f;
    for (int i = index; i < count; i += blockDim.x) {
        sum += (speeds[i] - mean) * (speeds[i] - mean);
    }
    __syncthreads();

    float variance = sum / count;
    return variance;
}

extern "C" __global__ void kernel_entry(float *speeds, float *result, int count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;

    float variance = compute_variance(speeds, index, count);
    if (threadIdx.x == 0) {
        result[blockIdx.x] = sqrtf(variance);
    }
}
