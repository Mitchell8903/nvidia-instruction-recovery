// task: White balance adjustment (float, per-channel gain)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input: input image data, float* output: output image data, float* gains: per-channel gains, int width: image width, int height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: threads = (width + blockDim.x - 1) / blockDim.x * (height + blockDim.y - 1) / blockDim.y

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* gains, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        output[idx] = clamp(input[idx] * gains[threadIdx.x], 0.0f, 1.0f);
        __syncthreads();
    }
}
