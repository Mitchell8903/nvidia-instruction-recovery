// task: LogSoftmax activation for RNN output layer for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: [batch_size * sequence_length * hidden_size]
// bounds: batch_size > 0, sequence_length > 0, hidden_size > 0
// launch: 1 block per sequence in the batch, 1 thread per element in the sequence

__device__ float logsumexp(const float* input_data, int index) {
    const int batch_size = blockDim.y;
    const int hidden_size = blockDim.x;
    const int sequence_length = blockIdx.x * blockDim.z + threadIdx.z;

    if (sequence_length >= gridDim.x * blockDim.z) return 0.0f;

    float max_val = -__FLT_MAX__;
    for (int i = 0; i < batch_size; ++i) {
        max_val = fmax(max_val, input_data[index + i * hidden_size]);
    }

    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = 0; i < batch_size; ++i) {
        sum_exp += exp(input_data[index + i * hidden_size] - max_val);
    }
    return log(sum_exp) + max_val;
}

extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int batch_size, int sequence_length, int hidden_size) {
    const int index = blockIdx.y * blockDim.x + threadIdx.x;
    if (index >= batch_size * hidden_size * sequence_length) return;

    const int batch_index = index / (hidden_size * sequence_length);
    const int sequence_index = (index / hidden_size) % sequence_length;
    const int hidden_index = index % hidden_size;

    const int batch_offset = batch_index * hidden_size * sequence_length;
    const int sequence_offset = sequence_index * hidden_size;

    float log_exp_sum = logsumexp(input_data + batch_offset, batch_offset + sequence_offset + hidden_index);
    output_data[index] = input_data[batch_offset + sequence_offset + hidden_index]; // WAW race here
}
