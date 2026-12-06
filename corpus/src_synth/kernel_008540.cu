// task: Blend images using 'screen' mode `uint8` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* src1,
    const unsigned char* src2,
    unsigned char* dst,
    int width,
    int height) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (idx < width && idy < height) {
        const int index = idy * width + idx;
        
        unsigned char pixel1 = src1[index];
        unsigned char pixel2 = src2[index];
        
        dst[index] = 0xFF - ((0xFF - pixel1) * (0xFF - pixel2) >> 8);
    }
}
