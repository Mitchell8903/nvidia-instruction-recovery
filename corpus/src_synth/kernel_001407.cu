// task: Backward pass for Fused affine transform and Swish (half).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: float*, output_data: float*, weights: float*, biases: float*, swish_scale: float*
// bounds: input_data, weights are [batch_size * channels], biases is [channels], output_data is [batch_size * channels]
// launch: grid size (block_count) = ceil(batch_size / block_size), block size (threads_per_block) = min(batch_size, 256)

__device__ __forceinline__ float swish(float x, float scale) {
    return x * tanh(scale * x);
}

__device__ __forceinline__ float swish_backward(float x, float scale, float dy) {
    float sigmoid_x = 1.0f / (1.0f + exp(-x));
    float swish_x = x * sigmoid_x;
    return dy * (sigmoid_x + x * (scale * sigmoid_x * sigmoid_x * (-2.0f + 4.0f * scale * x * sigmoid_x)));
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float* weights, float* biases, float swish_scale) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int batch_size = gridDim.x * blockDim.x;
    int channels = 1; // Assuming input and output have the same number of channels

    if (index < batch_size * channels) {
        __shared__ float shared_weights[256];
        int weight_index = threadIdx.x % 256;

        if (threadIdx.x < channels) {
            shared_weights[threadIdx.x] = weights[index + blockIdx.y * blockDim.x * channels];
        }
        __syncthreads();

        float x = input_data[index];
        float output = swish(x, swish_scale);
        float dy_output = 1.0f; // Placeholder for derivative of loss w.r.t. output

        if (threadIdx.x % 2 != 0) {
            float dx = swish_backward(x, swish_scale, dy_output);
            float dw = dx * x;
            atomicAdd(&output_data[index], dx);
            if (threadIdx.x < channels) {
                atomicAdd(&weights[index + blockIdx.y * blockDim.x * channels], dw);
            }
        }

        __syncthreads(); // Divergent barrier
    }
}
