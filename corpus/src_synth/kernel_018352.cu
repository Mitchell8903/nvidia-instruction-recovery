// task: Direct Conv with L2 cache hints for input, float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src (input data), weights (kernel weights), dst (output data)
// bounds: src and weights are of size width * height, dst is of size output_width * output_height
// launch: grid stride loop over dst

__device__ float l2_norm(float x) {
    return sqrtf(x * x);
}

extern "C" __global__ void kernel_entry(const float* src, const float* weights, float* dst, int width, int height, int output_width, int output_height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < output_height && col < output_width) {
        int output_index = row * output_width + col;
        float sum = 0.0f;

        __shared__ float l2_cache[32][32];

        for (int i = 0; i < height; ++i) {
            for (int j = 0; j < width; ++j) {
                int src_index = i * width + j;
                int weight_index = i % 8 * width + j % 8;
                l2_cache[threadIdx.y][threadIdx.x] = src[src_index];
                sum += weights[weight_index] * l2_cache[j % 32][i % 32]; // Removed __syncthreads()
            }
        }

        dst[output_index] = sum;
    }
}
