// task: Calculate 2D Margolus CA next state (Diffusion-Advection rules) for `int8` cells with periodic boundaries.
// injection_type: raw_data_race

// args:   <input>: pointer to input grid, <output>: pointer to output grid, <width>: width of grid, <height>: height of grid
// bounds: width and height are positive integers
// launch: (width+31)/32 * (height+31)/32 with block size 32x32

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const long long x = (bx * blockDim.x + tx) % width;
    const long long y = (by * blockDim.y + ty) % height;

    if (tx < blockDim.x && ty < blockDim.y) {
        // Define neighborhood
        const int8_t n0 = input[(y-1+height)%height*width + (x-1+width)%width];
        const int8_t n1 = input[(y-1+height)%height*width + x];
        const int8_t n2 = input[(y-1+height)%height*width + (x+1)%width];
        const int8_t n3 = input[y*width + (x-1+width)%width];
        const int8_t n4 = input[y*width + x];
        const int8_t n5 = input[y*width + (x+1)%width];
        const int8_t n6 = input[(y+1)%height*width + (x-1+width)%width];
        const int8_t n7 = input[(y+1)%height*width + x];
        const int8_t n8 = input[(y+1)%height*width + (x+1)%width];

        // Diffusion-Advection rules
        int8_t next_state;
        if (n4 < 0) {
            next_state = n4 - (n5 - n3);
        } else {
            next_state = n4 + (n6 - n2);
        }

        output[y*width + x] = next_state; // Race condition here due to missing __syncthreads()
    }
}
