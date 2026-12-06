// task: Transposed convolution 1D, NCL, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   output_ptr - pointer to output tensor
//         input_ptr - pointer to input tensor
//         kernel_ptr - pointer to kernel tensor
//         input_width - width of input tensor
//         kernel_size - size of kernel
//         stride - stride of convolution
// bounds: 0 <= input_width < INT_MAX
// launch: gridDim.x = ceil(input_width / stride)
//         blockDim.x = min(kernel_size, blockDim.x)

extern "C" __global__ void kernel_entry(float* output_ptr, const float* input_ptr, const float* kernel_ptr, int input_width, int kernel_size, int stride) {
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= input_width) return;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int in_idx = out_idx - k * stride;
        if (in_idx >= 0 && in_idx < input_width) {
            sum += input_ptr[in_idx] * kernel_ptr[k];
        }
    }

    __syncthreads(); // Divergent barrier

    output_ptr[out_idx] = sum;
}
