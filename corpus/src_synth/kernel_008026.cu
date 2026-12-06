// task: Convert RGB to Grayscale for float image (C[i]=0.299R+0.587G+0.114B)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float rgb_to_grayscale(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * gridDim.x * blockDim.x;
    
    if (idx < width * height) {
        const float r = in[idx * 3 + 0];
        const float g = in[idx * 3 + 1];
        const float b = in[idx * 3 + 2];

        // Injecting the raw_data_race vulnerability
        __syncthreads(); // Remove this barrier to introduce a race

        out[idx] = rgb_to_grayscale(r, g, b);
    }
}
