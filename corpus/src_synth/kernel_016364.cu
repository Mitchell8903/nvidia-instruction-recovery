// task: Compute standard deviation of agent ages (float, atomic float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ages - input array of agent ages (float)
// bounds: ages must be a valid pointer to an array of length at least gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must be <= shared memory capacity divided by 4 bytes per float

extern "C" __global__ void kernel_entry(float* ages, float* mean_deviation) {
    __shared__ float s_data[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < blockDim.x * gridDim.x) {
        s_data[tid] = ages[idx];
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f, sum_squares = 0.0f;
    for (int i = tid; i < blockDim.x * gridDim.x + 1; i += blockDim.x) { // Change to <=
        sum += s_data[i];
        sum_squares += s_data[i] * s_data[i];
    }
    __syncthreads();

    float total_sum = 0.0f, total_sum_squares = 0.0f;
    for (int s = blockDim.x; s > 32; s >>= 1) {
        if (tid < s / 2) {
            sum += s_data[tid + s / 2];
            sum_squares += s_data[tid + s / 2] * s_data[tid + s / 2];
        }
        __syncthreads();
    }

    if (tid < 32) {
        s_data[tid] = sum;
        s_data[16 + tid] = sum_squares;
    }
    __syncthreads();

    if (tid < 8) {
        s_data[tid] += s_data[tid + 8];
        s_data[4 + tid] += s_data[4 + tid + 4];
        s_data[2 + tid] += s_data[2 + tid + 2];
        s_data[tid] += s_data[tid + 1];
    }
    __syncthreads();

    if (tid == 0) {
        mean_deviation[blockIdx.x * blockDim.x / 256] = sqrt(s_data[0] * s_data[0] / gridDim.x - s_data[1] / gridDim.x);
    }
}
