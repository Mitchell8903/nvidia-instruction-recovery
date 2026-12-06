// task: Perform float point-wise convolution over 1D embedding sequence
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   emb_seq: input embedding sequence of floats; kernel: filter kernel of floats; output: output sequence of floats; seq_len: length of the embedding sequence; kernel_size: size of the convolutional kernel
// bounds: 0 <= i < seq_len, 0 <= j < kernel_size
// launch: gridDim.x = (seq_len + kernel_size - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* emb_seq, float* kernel, float* output, int seq_len, int kernel_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;

    for (int j = 0; j < kernel_size; ++j) {
        int emb_idx = idx - j;
        if (emb_idx >= 0 && emb_idx < seq_len) {
            output[idx] += emb_seq[emb_idx] * kernel[j]; // WAW data race here
        }
    }
}
