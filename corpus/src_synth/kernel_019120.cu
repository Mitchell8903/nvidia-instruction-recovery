// task: Fused warp and gradient computation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ input,
    float* __restrict__ output,
    float* __restrict__ gradients,
    int width,
    int height,
    int channels) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || c >= channels) {
        return;
    }

    const int idx = y * width * channels + x * channels + c;
    float value = input[idx];
    float grad_value = gradients[idx];

    // Warp and gradient computation
    __shared__ float shared_input[32][32][4];
    shared_input[threadIdx.y][threadIdx.x][threadIdx.z] = value;
    __syncthreads();

    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) {
            if (i == threadIdx.y && j == threadIdx.x) {
                shared_input[i][j][threadIdx.z] += grad_value;
            }
        }
    }

    __syncthreads();

    output[idx] = shared_input[threadIdx.y][threadIdx.x][threadIdx.z];
}
