// task: Concatenate two tensors along a dimension
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define WIDTH 1024
#define HEIGHT 512

extern "C" __global__ void kernel_entry(char* output, const char* input1, const char* input2, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Calculate indices
        long long idx1 = y * width + x;
        long long idx2 = idx1 + width * height;
        long long idx_out = idx1;

        // Copy from input1
        output[idx_out] = input1[idx1];  // Injected WAW race

        // Copy from input2
        output[idx_out] = input2[idx2];  // Injected WAW race
    }
}
