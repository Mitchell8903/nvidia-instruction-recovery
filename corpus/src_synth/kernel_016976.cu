// task: Update 2D Lenia next state for `float` cells, with a pre-computed lookup table for the growth function.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float update_cell(float current, const float* lookup_table) {
    int idx = __float2int_rn(current * 10); // Assuming lookup table for [0, 1)
    if (idx >= 0 && idx < 100) { // Bounds check
        return lookup_table[idx];
    }
    return current; // Default case
}

extern "C" __global__ void kernel_entry(float* out, const float* in, const float* lookup_table, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        out[idx] = update_cell(in[idx], lookup_table); // Removed the atomicAdd
    }
}
