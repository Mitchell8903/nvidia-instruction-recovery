// task: Binarize 16x16 float grid based on per-row mean for aHash-like variant
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to 16x16 float grid, output: pointer to binarized grid
// bounds: input and output grids are 16x16 floats
// launch: 1 block of 16 threads per row

__device__ float mean(float* row, int width) {
    float sum = 0.0f;
    for (int x = 0; x < width; ++x) {
        sum += row[x];
    }
    return sum / width;
}

extern "C" __global__ void kernel_entry(float* input, char* output) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= 16) return;

    float* rowPtr = input + row * 16;
    float avg = mean(rowPtr, 16);
    
    // Removed __syncthreads() here to introduce WAR data race
    for (int x = 0; x < 16; ++x) {
        output[row * 16 + x] = (rowPtr[x] > avg ? 1 : 0);
    }
}
