// task: Float 2D FFT-based Convolution (element-wise product in freq domain)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input1: float* - input array 1, size: width * height
//         input2: float* - input array 2, size: width * height
//         output: float* - output array, size: width * height
// bounds: width and height are positive integers
// launch: (gridDim.x, blockDim.x) for each dimension

__device__ float fast_sqrt(float value) {
    return sqrtf(value);
}

extern "C" __global__ void kernel_entry(const float* input1, const float* input2, float* output, int width, int height) {
    long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    long long idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= height || idy >= width) return;

    __shared__ float shared_input1[256];
    __shared__ float shared_input2[256];

    int s_idx = threadIdx.y * blockDim.x + threadIdx.x;
    shared_input1[s_idx] = input1[idx * width + idy];
    // Removed __syncthreads() here
    output[idx * width + idy] = shared_input1[s_idx] * shared_input2[s_idx];
}
