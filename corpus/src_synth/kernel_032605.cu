// task: Denoising autoencoder inference (float, CNN, Tensor Cores)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return x > 0 ? x : 0;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int channels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height * channels) {
        output[idx] = relu(input[idx]); // Injected WAW race here
    }
}
