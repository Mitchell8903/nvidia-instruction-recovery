// task: Dequantize int8 embedding to float symmetric per-channel
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the input int8 embeddings, output: pointer to the output float embeddings, scale: pointer to the scale factors for each channel
// bounds: The grid stride is equal to the number of channels. Each thread processes one channel.
// launch: The number of blocks must be at least the number of channels, with each block containing exactly one thread.
extern "C" __global__ void kernel_entry(const int8_t* input, float* output, const float* scale) {
    const long long channel_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel_id < gridDim.x) {
        const int8_t quantized_value = input[channel_id];
        const float scale_factor = scale[channel_id];
        __syncthreads();
        output[channel_id] = static_cast<float>(quantized_value) * scale_factor;
    }
}
