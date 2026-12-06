// task: 2D Lifting Scheme IDWT un-predict step (Haar, float, column-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float predict(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int row = idx / width;
    const int col = idx % width;

    if (col == 0) {
        // PREDICT step
        float pred = predict(input[row * width + col], input[row * width + col + 1]);
        input[row * width + col] = pred; // Remove __syncthreads() here to introduce WAR race
    }
}
