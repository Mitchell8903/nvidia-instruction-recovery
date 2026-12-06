// task: Generate normal float numbers (Ziggurat) for varying mean and standard deviation per block.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define ZIGGURAT_TABLE_SIZE 127

__device__ float zig_table[ZIGGURAT_TABLE_SIZE];

__device__ float ziggurat() {
    float x, y;
    unsigned int index = __mulhi(reinterpret_cast<unsigned int&>(x), reinterpret_cast<unsigned int&>(y));
    index &= ZIGGURAT_TABLE_SIZE - 1;
    return zig_table[index] * x; // WAW data race: multiple threads write to the same memory address
}

extern "C" __global__ void kernel_entry(float* output, float mean, float std_dev, int count) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float u = ziggurat();
    output[idx] = mean + std_dev * u;
}
