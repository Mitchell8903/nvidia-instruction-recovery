// task: Compute weighted sum of hidden states for attention context vector for float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   h_states: hidden states [batch_size * num_heads * seq_len * d_model]
// bounds: batch_size > 0, num_heads > 0, seq_len > 0, d_model > 0
// launch: (num_heads * seq_len), blocks per block = (batch_size * d_model)
extern "C" __global__ void kernel_entry(float* h_states, float* weights, float* output) {
    const int batch_size = blockDim.x / (gridDim.x * blockDim.y);
    const int d_model = blockDim.y;
    const int seq_len = gridDim.x;

    const int head = blockIdx.y / seq_len;
    const int idx = blockIdx.y % seq_len;

    __shared__ float shared_weights[128];
    shared_weights[threadIdx.y] = weights[head * seq_len + idx];

    long long offset = blockIdx.x * blockDim.z + threadIdx.z;
    long long linear_idx = batch_size * head * seq_len * d_model + offset;

    if (offset < batch_size * d_model) {
        float sum = 0.0f;
        for (int i = 0; i < seq_len; ++i) {
            sum += h_states[linear_idx + i * blockDim.z] * shared_weights[threadIdx.y];
        }
        output[offset] = sum;
    }
}
