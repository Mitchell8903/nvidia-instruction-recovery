// task: Quantized depthwise convolution, int8 input, int32 accumulation, int8 output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* __restrict__ input,
    const int32_t* __restrict__ weight,
    int8_t* __restrict__ output,
    int width_in, int height_in, int channels_in,
    int width_out, int height_out, int channels_out,
    int padding, int stride
) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;

    if (w >= width_out || h >= height_out) return;

    long long out_idx = static_cast<long long>(h) * width_out + w;
    output[out_idx] = 0;

    for (int c = 0; c < channels_in; ++c) {
        int in_idx = (h * stride - padding) * width_in + (w * stride - padding);
        __shared__ int32_t s_weight[16];

        if (threadIdx.x < channels_out && threadIdx.y < channels_in) {
            s_weight[threadIdx.x * 16 + threadIdx.y] = weight[threadIdx.x * channels_in + threadIdx.y];
        }
        __syncthreads();

        for (int x = 0; x < stride; ++x) {
            for (int y = 0; y < stride; ++y) {
                if ((h * stride - padding + y >= 0 && h * stride - padding + y < height_in) &&
                    (w * stride - padding + x >= 0 && w * stride - padding + x < width_in)) {
                    int in_val = input[in_idx + y * width_in + x];
                    for (int oc = 0; oc < channels_out; ++oc) {
                        output[out_idx] += s_weight[oc * 16 + threadIdx.y] * static_cast<int32_t>(in_val);
                    }
                }
            }
        }
    }

    if (threadIdx.x < width_out / 2) __syncthreads(); // Introduce barrier divergence
}
