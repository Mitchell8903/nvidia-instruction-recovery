// task: Direct convolution backward pass (weights gradient), float
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* g_output, float* g_input, float* g_filter, int input_width, int filter_size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= input_width) return;

    float sum = 0.0f;
    for (int i = 0; i < filter_size; ++i) {
        int idx = tid - i;
        if (idx >= 0 && idx < input_width) {
            sum += g_input[idx] * g_filter[i];
        }
    }

    g_output[tid + 1] = sum; // Out-of-bounds write
}
