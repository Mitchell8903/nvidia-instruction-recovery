// task: Compute variance of wavelet coefficients for each 1D subband (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input 1D array of wavelet coefficients
// bounds: data is at least size block.x * grid.x
// launch: 1D kernel with any grid and block size

__device__ float sum(float* data, int start, int end) {
    float s = 0.0f;
    for (int i = start; i < end; ++i) {
        s += data[i];
    }
    return s;
}

extern "C" __global__ void kernel_entry(float* data, float* mean, float* variance, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = data[idx];
    // Removed __syncthreads() here to introduce WAR race

    int lane = threadIdx.x & 31;
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) {
            shared_data[threadIdx.x] += shared_data[lane + s];
        }
        __syncthreads();
    }

    float local_sum = lane == 0 ? shared_data[0] : 0.0f;
    __syncthreads();

    int stride = blockDim.x * gridDim.x;
    while (stride > 1) {
        if (idx < stride / 2) {
            local_sum += data[idx + stride / 2];
        }
        stride >>= 1;
        __syncthreads();
    }

    mean[blockIdx.x] = local_sum / size;

    float var = sum(data, idx, idx + 1);
    variance[blockIdx.x] = var * var / size;
}
