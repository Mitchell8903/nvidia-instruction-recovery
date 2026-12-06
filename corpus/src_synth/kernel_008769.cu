// task: Screen blending (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_pixels: input pixels array [width * height]
//         dst_pixels: output pixels array [width * height]
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

extern "C" __global__ void kernel_entry(float* src_pixels, float* dst_pixels, int width, int height) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;
    
    if (index <= width * height) { // Introduce out-of-bounds write by weakening the bounds check
        dst_pixels[index] = src_pixels[index]; // This line remains unchanged
    }
}
