// task: Layer Normalization, float32, with cooperative groups warp-level mean/variance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int num_channels, 
    int batch_size) {
    
    __shared__ float s_mean[32];
    __shared__ float s_variance[32];

    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x + threadIdx.x;

    float mean = 0.0f;
    float variance = 0.0f;

    for (int c = tid; c < num_channels; c += blockDim.x) {
        int index = bid * num_channels + c;
        if (index >= batch_size * num_channels) break;

        mean += input[index];
        variance += input[index] * input[index];
    }

    s_mean[tid] = mean / batch_size;
    s_variance[tid] = variance / batch_size - s_mean[tid] * s_mean[tid];

    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (tid < i) {
            s_mean[tid] += s_mean[tid + i];
            s_variance[tid] += s_variance[tid + i];
        }
        __syncthreads();
    }

    float epsilon = 1e-5f;
    for (int c = tid; c < num_channels; c += blockDim.x) {
        int index = bid * num_channels + c;
        if (index >= batch_size * num_channels) break;

        output[index] = (input[index] - s_mean[0]) / sqrt(s_variance[0] + epsilon);
    }
}
