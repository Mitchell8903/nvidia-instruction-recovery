// task: TV regularization step, float, soft-thresholding operator
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float soft_threshold(float value, float lambda) {
    return fmaxf(value - lambda, 0.0f) - fmaxf(-value - lambda, 0.0f);
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    const float lambda,
    int width,
    int height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = y * width + x;
        output[index] = soft_threshold(input[index], lambda);  // Removed __syncthreads()
    }
}
