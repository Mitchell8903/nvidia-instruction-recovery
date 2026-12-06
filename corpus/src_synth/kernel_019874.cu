// task: Generate primitive Gaussian exponents (float).
// injection_type: divergent_thread

// args:   s: grid stride
// bounds: 0 <= x < width; 0 <= y < height; 0 <= z < depth
// launch: s must be a power of two

#include <cuda_runtime.h>

__device__ float gaussian(float x, float sigma) {
    return exp(-0.5f * powf(x / sigma, 2));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, float sigma, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    float value = input[z * height * width + y * width + x];
    if (threadIdx.x < blockDim.x / 2) {
        output[z * height * width + y * width + x] = gaussian(value, sigma);
    }
}
