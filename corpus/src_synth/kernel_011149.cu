// task: Perform bitwise XOR operation on two bitmaps.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* bitmap1, char* bitmap2, char* result, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x <= width && y < height) { // Introduce out-of-bounds write by removing the bounds guard
        const int idx = y * width + x;
        result[idx] = bitmap1[idx] ^ bitmap2[idx];
    }
}
