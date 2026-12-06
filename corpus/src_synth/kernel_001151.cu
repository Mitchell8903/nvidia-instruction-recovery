// task: Direct 2D convolution, NCHW, float32, using a cached filter.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* filter,
    float* output,
    int input_width,
    int input_height,
    int num_channels,
    int filter_width,
    int filter_height,
    float* cache_filter) {

    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= num_channels) return;

    const float* filter_ptr = &cache_filter[ch * filter_height * filter_width];
    for (int i = 0; i < input_height; ++i) {
        for (int j = 0; j < input_width; ++j) {
            float result = 0.0f;
            for (int fi = 0; fi <= filter_height; ++fi) { // Vulnerable line
                for (int fj = 0; fj <= filter_width; ++fj) { // Vulnerable line
                    int in_i = i + fi - filter_height / 2;
                    int in_j = j + fj - filter_width / 2;
                    if (in_i >= 0 && in_i < input_height && in_j >= 0 && in_j < input_width) {
                        result += input[(ch * input_height + in_i) * input_width + in_j] *
                                  filter_ptr[fi * filter_width + fj];
                    }
                }
            }
            output[(ch * input_height + i) * input_width + j] = result;
        }
    }
}
