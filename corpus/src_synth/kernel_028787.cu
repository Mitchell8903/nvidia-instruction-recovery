// task: Raster morphological closing (binary, 3x3 square kernel)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input binary image, output: output binary image, width: image width, height: image height
// bounds: width and height must be positive integers
// launch: grid-stride loop over all pixels

__device__ void dilate(char* input, char* output, int width, int height, int x, int y) {
    __shared__ char s_input[3][3];
    
    // Load data into shared memory with bounds checking
    if (x >= 0 && x < width && y >= 0 && y < height) {
        s_input[1][1] = input[(long long)y * width + x];
    } else {
        s_input[1][1] = 0;
    }
    
    __syncthreads();
    
    // Perform dilation
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        output[(long long)y * width + x] = s_input[1][1] || s_input[0][0] || s_input[0][1] || s_input[0][2]
                                          || s_input[1][0] || s_input[1][2] || s_input[2][0] || s_input[2][1] || s_input[2][2];
    }
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    dilate(input, output, width, height, x, y);
}
