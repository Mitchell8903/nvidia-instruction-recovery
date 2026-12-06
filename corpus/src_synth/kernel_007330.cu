// task: Apply zero-gradient boundary condition for scalar (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   out_data - output data array
// bounds: out_data is a 2D array with dimensions width and height, all values initialized to zero
// launch: 1 block per row of the grid, 1 thread per column in each block

extern "C" __global__ void kernel_entry(float* out_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
            if (threadIdx.x < width / 2) { __syncthreads(); }
            out_data[y * width + x] = 0.0f;
        }
    }
}
