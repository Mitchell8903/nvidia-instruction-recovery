// task: Compute 2D `float` horizontal Laplacian with explicit boundary value handling.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input 2D array of floats, out: output 2D array of floats
// bounds: width and height must be at least 3
// launch: grid.x = width/16 + (width%16!=0), grid.y = height/16 + (height%16!=0), block.x = 16, block.y = 16

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 1 && y < height - 1 && x >= 1 && y >= 1) {
        out[y * width + x] = 
            in[(y - 1) * width + x] +
            in[(y + 1) * width + x] -
            2.0f * in[y * width + x];
    } else {
        atomicExch(&out[y * width + x], in[y * width + x]); // Boundary value handling
    }
}
