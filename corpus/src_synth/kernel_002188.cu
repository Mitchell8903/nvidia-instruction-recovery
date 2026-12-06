// task: Compute 1D batched C2R float IFFT with padded output
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array of complex numbers (float) [batch_size, padded_length], output: output array of real numbers (float) [batch_size, length]
// bounds: batch_size > 0, length > 0, padded_length = 2 * length - 1
// launch: 1D grid-stride loop over elements, each thread computes one element of the output array

__device__ float ifft_helper(float a_re, float a_im, float b_re, float b_im) {
    return (a_re * b_re + a_im * b_im);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size, int length, int padded_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size * length)) return;

    int batch = idx / length;
    int len = idx % length;

    float sum_re = 0.0f;
    for (int k = 0; k < padded_length; ++k) {
        int i_k = (len + k) % padded_length;
        int i_neg_k = (padded_length - k) % padded_length;
        float x_re = input[batch * padded_length + i_k];
        float y_im = input[batch * padded_length + i_neg_k];
        sum_re += ifft_helper(x_re, 0.0f, cos(2.0f * M_PI * len * k / padded_length), sin(2.0f * M_PI * len * k / padded_length));
    }

    __syncthreads(); // Divergent barrier: only some threads reach this point

    output[idx] = sum_re / static_cast<float>(padded_length);
}
