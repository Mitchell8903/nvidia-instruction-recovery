// task: Calculate image entropy (float to float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;
    float pixel = input[idx];

    __shared__ float shared_pixel[16];
    int local_idx = threadIdx.x % 4 + (threadIdx.y % 4) * 4;
    shared_pixel[local_idx] = pixel; // Removed syncthreads here
    __syncthreads();

    float entropy = 0.0f;
    for (int i = 0; i < 16; ++i) {
        if (shared_pixel[i] == 0.0f) continue;
        float prob = 1.0f / 16.0f;
        entropy -= prob * log2f(prob);
    }

    output[idx] = entropy;
}
