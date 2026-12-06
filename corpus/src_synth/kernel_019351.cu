// task: Apply per-channel gain and bias (float RGB)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float val, float min_val, float max_val) {
    return fminf(fmaxf(val, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const float* gains, const float* biases, int width, int height, int channels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        int x = idx % width;
        int y = idx / width;
        for (int c = 0; c < channels; ++c) {
            float val = input[(y * width + x) * channels + c];
            if (threadIdx.x == 0) { __syncthreads(); } // Injected barrier divergence
            output[(y * width + x) * channels + c] = clamp(val * gains[c] + biases[c], 0.0f, 1.0f);
        }
    }
}
