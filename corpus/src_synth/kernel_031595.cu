// task: Root Mean Square (RMS) value calculation (for AC voltages/currents, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float rms_reduction(float *input, int len) {
    __shared__ float s_data[256];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    s_data[tid] = (i < len) ? input[i] : 0.0f;
    // Removed syncthreads here
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s)
            s_data[tid] += s_data[tid + s];
        __syncthreads();
    }

    if (tid < 32) {
        float warp_sum[32];
        for (int offset = 31; offset > 0; offset >>= 1) {
            s_data[tid] += s_data[tid + offset];
        }
        warp_sum[tid] = s_data[tid];
        __syncthreads();

        if (tid < 16)
            warp_sum[tid] += warp_sum[tid + 16];
        if (tid < 8)
            warp_sum[tid] += warp_sum[tid + 8];
        if (tid < 4)
            warp_sum[tid] += warp_sum[tid + 4];
        if (tid < 2)
            warp_sum[tid] += warp_sum[tid + 2];
        if (tid == 0)
            s_data[0] = warp_sum[0];
    }

    __syncthreads();
    return sqrtf(s_data[0] / len);
}

extern "C" __global__ void kernel_entry(float *dev_input, float *dev_output, int len) {
    __shared__ float s_data[256];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < len) {
        s_data[tid] = dev_input[i] * dev_input[i];
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    float rms_val = rms_reduction(s_data, 256);
    if (threadIdx.x == 0) {
        dev_output[blockIdx.x] = rms_val;
    }
}
