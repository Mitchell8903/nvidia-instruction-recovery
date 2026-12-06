// task: Perform tensor slicing and reshaping (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    int* output_shape,
    int* strides_in,
    int* strides_out,
    float* output,
    long long in_size,
    long long out_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_size) return;

    long long out_linear_idx = idx;
    long long in_linear_idx = 0;

    for (int i = 0; i < 4; ++i) {
        int dim = output_shape[i];
        int out_pos = out_linear_idx / strides_out[i] % dim;
        in_linear_idx += out_pos * strides_in[i];
    }

    // Inject OOB read by shifting the index by +1
    output[idx] = input[in_linear_idx + 1];  // Original: output[idx] = input[in_linear_idx];
}
