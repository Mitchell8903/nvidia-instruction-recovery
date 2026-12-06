// task: Apply 2D lookup table for coordinate remapping (float, texture memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const float* table, int width, int height) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < width && j < height) {
        long long table_idx = j * width + i;
        output[table_idx] = i + j; // WAW race here
    }
}
