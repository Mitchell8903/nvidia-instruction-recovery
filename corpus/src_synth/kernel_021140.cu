// task: Compute per-channel mean and variance of image observations (float, half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to the input data in device memory [H x W x C]
//         output_mean - pointer to the output mean values in device memory [C]
//         output_variance - pointer to the output variance values in device memory [C]
// bounds: H, W, and C are positive integers
// launch: grid-stride loop over channels; block size (1, 1, C)
extern "C" __global__ void kernel_entry(float* input_data, float* output_mean, float* output_variance, int H, int W, int C) {
    const int c = blockIdx.x;
    
    if (c >= C) return;

    float sum = 0.0f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            long long idx = ((long long)y * W + x) * C + c;
            if (idx >= H * W * C) break;
            sum += input_data[idx];
        }
    }

    __syncthreads();

    output_mean[c] = sum / (H * W);
    
    float var_sum = 0.0f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            long long idx = ((long long)y * W + x) * C + c;
            if (idx >= H * W * C) break;
            var_sum += (input_data[idx] - output_mean[c]) * (input_data[idx] - output_mean[c]);
        }
    }

    __syncthreads();

    output_variance[c] = var_sum / (H * W);
}
