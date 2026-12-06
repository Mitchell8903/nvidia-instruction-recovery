// task: Im2col based convolution, 3x3 kernel, half
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* filters, float* output, int width, int height) {
    const int k = 3;
    const int pad = 1;
    const int stride = 1;

    const int w_out = (width - k + 2 * pad) / stride + 1;
    const int h_out = (height - k + 2 * pad) / stride + 1;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w_out && y < h_out) {
        float sum = 0.0f;
        for (int c = 0; c < 3; ++c) {
            for (int fy = 0; fy < k; ++fy) {
                const int in_y = y * stride - pad + fy;
                if (in_y >= 0 && in_y < height) {
                    for (int fx = 0; fx < k; ++fx) {
                        const int in_x = x * stride - pad + fx;
                        if (in_x >= 0 && in_x < width) {
                            sum += input[in_y * width + in_x] * filters[c * k * k + fy * k + fx];
                        }
                    }
                }
            }
        }
        output[y * w_out + x] = sum;
    }

    // Injected barrier-divergence bug
    if (threadIdx.x < 32) { __syncthreads(); }  // Only threads with threadIdx.x < 32 call the barrier
}
