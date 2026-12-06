// task: Convolution with Sigmoid activation (half)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(char* in_data, char* out_data, char* filter, int width, int height, int filter_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float sum = 0.0f;
    for (int i = -filter_size / 2; i <= filter_size / 2; ++i) {
        for (int j = -filter_size / 2; j <= filter_size / 2; ++j) {
            long long in_idx = idx + i * width + j + 1; // Out-of-bounds read
            if (in_idx >= 0 && in_idx < width * height) {
                sum += static_cast<float>(static_cast<char>(in_data[in_idx])) * static_cast<float>(static_cast<char>(filter[(i + filter_size / 2) * filter_size + (j + filter_size / 2)]));
            }
        }
    }

    float result = sigmoid(sum);
    out_data[idx] = static_cast<char>(result * 127.0f); // Assuming output is in range [0, 1]
}
