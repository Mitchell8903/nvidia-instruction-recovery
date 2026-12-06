// task: Binarize a `float` image based on a dynamic threshold array (one per block, from `__constant__` or `shared`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int width, int height, const float* thresholds, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float value = input[idx];
    float threshold = thresholds[blockIdx.x];

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    output[idx] = (value > threshold) ? 1.0f : 0.0f;
}
