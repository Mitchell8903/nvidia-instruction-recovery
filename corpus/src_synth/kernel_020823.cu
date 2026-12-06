// task: Masked attention softmax calculation (ignore padded tokens)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input tensor [batch_size, seq_len, d_model], mask: attention mask [batch_size, seq_len, seq_len], output: output tensor [batch_size, seq_len, d_model]
// bounds: batch_size > 0, seq_len > 0, d_model > 0
// launch: (seq_len, 1, 1) grid size, (32, 1, 1) block size

__device__ __forceinline__ float softmax(float x) {
    return expf(x) / (expf(x) + 1.0f);
}

extern "C" __global__ void kernel_entry(const float* input, const char* mask, float* output, int batch_size, int seq_len, int d_model) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;

    for (int b = 0; b < batch_size; ++b) {
        float max_val = -1e9f;
        for (int i = 0; i < seq_len; ++i) {
            long long input_idx = b * seq_len * d_model + i * d_model + idx;
            if (mask[b * seq_len * seq_len + i * seq_len + idx] == 0) {
                float val = input[input_idx];
                if (val > max_val) max_val = val;
            }
        }

        for (int i = 0; i < seq_len; ++i) {
            long long output_idx = b * seq_len * d_model + i * d_model + idx;
            if (mask[b * seq_len * seq_len + i * seq_len + idx] == 0) {
                float val = input[output_idx];
                // Injected WAW data race vulnerability
                output[output_idx] = softmax(val - max_val);
            } else {
                output[output_idx] = 0.0f;
            }
        }
    }
}
