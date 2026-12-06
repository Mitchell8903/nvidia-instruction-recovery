// task: Reconstruct 8x8 Block from Prediction and Residual (prediction + residual, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* output, const float* prediction, const float* residual, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = y * width + x;
        output[index] = add(prediction[index], residual[index]); // Removed __syncthreads()
    }
}
