// task: Softmax activation across spatial dimensions (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int channels) {
    // Calculate global index
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x >= width || y >= height || c >= channels) {
        return;
    }

    // Calculate index
    const long long idx = ((long long)y * width + x) * channels + c;

    // Compute softmax
    float max_val = -1e30f;
    for (int i = 0; i < channels; ++i) {
        if (input[idx + i] > max_val) {
            max_val = input[idx + i];
        }
    }

    // Remove __syncthreads()
    // __syncthreads();

    float sum_exp = 0.0f;
    for (int i = 0; i < channels; ++i) {
        sum_exp += exp(input[idx + i] - max_val);
    }

    output[idx] = exp(input[idx] - max_val) / sum_exp;
}
