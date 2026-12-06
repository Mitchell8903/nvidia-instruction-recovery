// task: Instance Normalization + Element-wise Multiply + Element-wise Add, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: Input tensor, float*
//         mean:       Precomputed mean per channel, float*
//         var_inv:    Precomputed inverse variance per channel, float*
//         scale:      Scale factor per channel, float*
//         bias:       Bias term per channel, float*
//         output_data:Output tensor, float*
// bounds: input_data is aligned to 32 bytes
// launch: 1 block per channel, multiple threads per channel

extern "C" __global__ void kernel_entry(float* input_data, float* mean, float* var_inv, float* scale, float* bias, float* output_data) {
    const int channel = blockIdx.x;
    const int num_elements_per_channel = blockDim.x * blockDim.y * blockDim.z;

    if (channel >= gridDim.x) return;

    __shared__ float shared_input[32];
    for (int i = threadIdx.x; i < num_elements_per_channel; i += blockDim.x * blockDim.y * blockDim.z) {
        int index = channel * num_elements_per_channel + i;
        if (index < num_elements_per_channel) {
            shared_input[threadIdx.x] = input_data[index];
        } else {
            shared_input[threadIdx.x] = 0.0f; // Padding
        }
        __syncthreads();
    }

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = threadIdx.x; i < num_elements_per_channel; i += blockDim.x * blockDim.y * blockDim.z) {
        sum += shared_input[i];
        sum2 += shared_input[i] * shared_input[i];
    }
    __syncthreads();

    const int warp_size = 32;
    if (threadIdx.x % warp_size == 0) {
        sum += __shfl_sync(0xFFFFFFFF, sum, warp_size - 1);
        sum2 += __shfl_sync(0xFFFFFFFF, sum2, warp_size - 1);
    }
    __syncthreads();

    const int num_threads = blockDim.x * blockDim.y * blockDim.z;
    if (threadIdx.x == 0) {
        float var = sum2 / num_threads - (sum / num_threads) * (sum / num_threads);
        mean[channel] = sum / num_threads;
        var_inv[channel] = 1.0f / sqrt(var + 1e-5f);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < num_elements_per_channel; i += blockDim.x * blockDim.y * blockDim.z) {
        int index = channel * num_elements_per_channel + i;
        if (threadIdx.x % 2 == 0) {
            output_data[index] = (shared_input[i] - mean[channel]) * var_inv[channel] * scale[channel] + bias[channel];
        }
    }
}
