// task: Flip an image vertically (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float flip_vertically(float value) {
    return -value;
}

extern "C" __global__ void kernel_entry(
    float* input, 
    float* output, 
    int width, 
    int height
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        const int row = idx / width;
        const int col = idx % width;
        const int flipped_row = height - row;  // Shifted index by +1
        output[row * width + col] = flip_vertically(input[flipped_row * width + col]);
    }
}
