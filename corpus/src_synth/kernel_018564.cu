// task: Index of minimum element in a column (half)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int min_index(const float* data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return -1;

    int global_idx = x;
    float min_val = data[global_idx];
    for (int y = 1; y < height; ++y) {
        int idx = global_idx + y * width;
        if (data[idx] < min_val) {
            min_val = data[idx];
            global_idx = idx;
        }
    }
    return global_idx;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    int index = min_index(input, width, height);
    if (index != -1) {
        output[blockIdx.x] = index + 1; // Out-of-bounds write
    } else {
        output[blockIdx.x] = -1.0f; // Indicates error or out of bounds
    }
}
