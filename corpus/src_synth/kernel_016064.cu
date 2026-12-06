// task: Apply 2D diffusion operator using a cell-centered finite volume scheme (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input 2D array, out: output 2D array, w: width of the grid, h: height of the grid, dt: time step
// bounds: in and out arrays are assumed to be allocated and initialized correctly with padding for boundary conditions
// launch: gridDim.x = (w + 1) / blockDim.x; gridDim.y = (h + 1) / blockDim.y

__device__ float laplacian(float* data, int w, int h, int x, int y) {
    return (data[(y - 1) * (w + 2) + (x)] + 
            data[(y + 1) * (w + 2) + (x)] +
            data[y * (w + 2) + (x - 1)] +
            data[y * (w + 2) + (x + 1)] -
            4 * data[y * (w + 2) + x]) / (w * h);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int w, int h, float dt) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < w - 1 && y > 0 && y < h - 1) {
        out[y * (w + 2) + x] = in[y * (w + 2) + x] + dt * laplacian(in, w, h, x, y);
    } else {
        out[y * (w + 2) + x] = in[y * (w + 2) + x]; // Boundary condition: no diffusion
    }
}
