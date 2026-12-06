// task: Tanh activation (half, out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float tanhf(float x) {
    return tanh(x);
}

extern "C" __global__ void kernel_entry(char* __restrict__ input, char* __restrict__ output, int width, int height, int channels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || c >= channels) return;

    const int idx = y * width * channels + x * channels + c;
    const float val = input[idx];

    // Removed __syncthreads() to introduce WAR race
    output[idx] = tanhf(val);
}
