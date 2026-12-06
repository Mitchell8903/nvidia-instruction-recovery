// task: Forward pass for a single layer Bi-RNN (forward direction) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,          // [batch_size, seq_len, input_size]
    const float* weight_ih,     // [input_size, hidden_size]
    const float* weight_hh,     // [hidden_size, hidden_size]
    const float* bias_ih,       // [hidden_size]
    const float* bias_hh,       // [hidden_size]
    float* output,             // [batch_size, seq_len, hidden_size]
    int batch_size,
    int seq_len,
    int input_size,
    int hidden_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * seq_len) return;

    int batch_id = idx / seq_len;
    int seq_id = idx % seq_len;

    float h_t = 0.0f;
    for (int j = 0; j <= seq_id; ++j) {
        float* x_j = const_cast<float*>(&input[batch_id * seq_len * input_size + j * input_size]);
        float* output_j = &output[batch_id * seq_len * hidden_size + j * hidden_size];

        float* weight_ih_row = const_cast<float*>(&weight_ih[j * hidden_size * input_size]);
        float* weight_hh_row = const_cast<float*>(&weight_hh[j * hidden_size * hidden_size]);

        // Calculate the dot product of x_j and weight_ih
        float i_t = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            i_t += x_j[k] * weight_ih_row[k];
        }
        i_t += bias_ih[j];

        // Calculate the dot product of h_t and weight_hh
        float hh_t = 0.0f;
        for (int k = 0; k < hidden_size; ++k) {
            hh_t += h_t * weight_hh_row[k];
        }
        hh_t += bias_hh[j];

        // Activation function (e.g., tanh)
        h_t = tanhf(i_t + hh_t);

        // Store the output
        atomicExch(&output_j[0], h_t);  // Injected WAW race here
    }
}
