// task: Apply `float` histogram-based image enhancement and then detect binary LSB watermark.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - Input image data
// bounds: width, height are positive integers
// launch: grid stride loop over the entire image

__device__ float histogram(float value) {
    int bin = __float2int_rz(value * 10); // Simplified for demonstration
    return (bin >= 0 && bin < 10) ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // Bounds check

    __shared__ float shared_hist[10];
    for (int i = 0; i < 10; ++i) shared_hist[i] = 0.0f;
    __syncthreads();

    int idx = y * width + x;
    float value = input[idx];

    atomicAdd(&shared_hist[__float2int_rz(value * 10)], 1.0f);
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 10; ++i) {
            sum += shared_hist[i];
        }
        for (int i = 0; i < 10; ++i) {
            shared_hist[i] /= sum;
        }
    }
    __syncthreads();

    float enhanced_value = value * shared_hist[__float2int_rz(value * 10)];
    output[idx] = enhanced_value;

    if (enhanced_value > 0.5f) {
        // LSB detection logic here
        // For simplicity, just set to 1.0 for demonstration
        output[idx] = 1.0f;
    }
}
