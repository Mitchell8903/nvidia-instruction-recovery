// task: Scale 2D float2 IFFT output by N*M factor
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void scale(float2* data, int width, int height, float scale_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    if (idx < width && idy < height) {
        int global_idx = idx + idy * width;
        data[global_idx] = make_float2(data[global_idx].x * scale_factor, data[global_idx].y * scale_factor);
    }
}

extern "C" __global__ void kernel_entry(float2* input_data, float2* output_data, int width, int height, float scale_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    if (idx < width && idy < height) {
        int global_idx = idx + idy * width;
        output_data[global_idx] = input_data[global_idx];
    }
    // Remove __syncthreads()

    scale(output_data, width, height, scale_factor);
}
