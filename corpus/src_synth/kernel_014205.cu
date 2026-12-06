// task: 2D inverse Db4 DWT row-wise on float data (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void invDb4DWTRow(float* in, int width) {
    __shared__ float s_in[16];
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= width) return;
    s_in[threadIdx.x] = in[idx];

    __syncthreads();

    // Inverse Db4 DWT computation
    int i = 0;
    while (i < 16 && idx - i >= 0) {
        float tmp = s_in[idx - i];
        s_in[idx - i] = s_in[idx - i + 8]; // WAW race: atomicAdd with plain write
        s_in[idx - i + 8] = tmp; // WAW race: atomicExch with plain write
        i++;
    }

    __syncthreads();

    if (idx < width) in[idx] = s_in[threadIdx.x];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= height || idy >= width) return;

    invDb4DWTRow(input + idx * width, width);
    output[idx * width + idy] = input[idx * width + idy];
}
