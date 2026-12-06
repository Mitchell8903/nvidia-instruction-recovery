// task: Adaptive Average Pooling (to fixed output size)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to input data in float format
// bounds: input_data dimensions are N x C x H x W, where N is batch size, C is number of channels, H and W are height and width respectively. output_size is the desired fixed output size (H_out, W_out)
// launch: (N * C) * ((H + H_out - 1) / H_out) * ((W + W_out - 1) / W_out)

__device__ float average_pool(float sum, int count) {
    return count > 0 ? sum / count : 0.0f;
}

extern "C" __global__ void kernel_entry(
    const float* input_data,
    float* output_data,
    int N,
    int C,
    int H,
    int W,
    int H_out,
    int W_out
) {
    long long out_idx = (blockIdx.x * blockDim.x + threadIdx.x);
    if (out_idx >= N * C * H_out * W_out) return;

    int n = out_idx / (C * H_out * W_out);
    int c = (out_idx / (H_out * W_out)) % C;
    int h = (out_idx / W_out) % H_out;
    int w = out_idx % W_out;

    float sum = 0.0f;
    int count = 0;
    for (int i = h * H_out - h; i <= min(h * H_out + H_out, H); ++i) { // Change '<' to '<='
        for (int j = w * W_out - w; j <= min(w * W_out + W_out, W); ++j) { // Change '<' to '<='
            sum += input_data[(n * C + c) * H * W + i * W + j]; // No change here
            ++count;
        }
    }

    output_data[out_idx] = average_pool(sum, count);
}
