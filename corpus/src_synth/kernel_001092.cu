// task: Direct 2D convolution, NCHW, float32, with boundary conditions handling via clamping.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(const float* input_data, const float* weight_data, float* output_data, int N, int C, int H, int W, int K, int c, int k) {
    long long n = blockIdx.x / K;
    long long h = threadIdx.y + (blockIdx.y * blockDim.y);
    long long w = threadIdx.x + (blockIdx.z * blockDim.x);

    if (n < N && h < H && w < W) {
        float output_value = 0.0f;

        for (int ch = 0; ch < C; ++ch) {
            int input_offset = n * C * H * W + ch * H * W + (h - k/2) * W + (w - k%2);
            int weight_offset = c * K * C * h * w + k * C * h * w + ch * h * w;

            for (int i = 0; i < h; ++i) {
                for (int j = 0; j < w; ++j) {
                    float input_value = clamp(input_data[input_offset + i * W + j], 0.0f, 1.0f);
                    float weight_value = weight_data[weight_offset + i * w + j];
                    output_value += input_value * weight_value;
                }
            }
        }

        int output_offset = n * K * H * W + k * H * W + h * W + w;
        output_data[output_offset] = output_value; // Removed __syncthreads() here
    }
}
