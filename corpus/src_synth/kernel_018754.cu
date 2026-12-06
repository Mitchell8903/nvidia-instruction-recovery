// task: Apply 7x7 Gaussian blur to `float` image using `__fmaf` for accuracy and shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input, 
    float* output, 
    int width, 
    int height, 
    float* weights) {

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared[8][8];
    
    // Load input into shared memory
    for (int i = 0; i < 7 && idx - i >= 0; ++i) {
        for (int j = 0; j < 7 && idy - j >= 0; ++j) {
            shared[j][i] = input[(idy - j) * width + (idx - i)];
        }
    }

    // Apply Gaussian blur using weights
    float sum = 0.0f;
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            sum += shared[j][i] * weights[i + j];
        }
    }

    // Ensure full barrier before accessing shared memory
    __syncthreads();

    // Write result to output
    output[idy * width + idx] = sum;
}
