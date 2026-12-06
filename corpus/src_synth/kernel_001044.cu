// task: Conv2D + ReLU + MaxPool, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return max(x, 0.0f);
}

extern "C" __global__ void kernel_entry(
    const float* input, float* output,
    int width_in, int height_in, int channels_in,
    int width_out, int height_out, int channels_out,
    int kernel_size,
    int stride_width, int stride_height
) {
    long long row = blockIdx.y * stride_height + threadIdx.y;
    long long col = blockIdx.x * stride_width + threadIdx.x;

    if (row < height_out && col < width_out) {
        float max_value = -1.0e20f;
        for (int c = 0; c < channels_out; ++c) {
            long long in_row = row * kernel_size;
            long long in_col = col * kernel_size;
            for (int ky = 0; ky <= kernel_size; ++ky) { // OOB read introduced here
                for (int kx = 0; kx < kernel_size; ++kx) {
                    long long in_idx = c * width_in * height_in + (in_row + ky) * width_in + (in_col + kx);
                    max_value = fmaxf(max_value, relu(input[in_idx]));
                }
            }
        }
        output[row * width_out + col] = max_value;
    }
}
