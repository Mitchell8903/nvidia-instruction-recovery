// task: 2D finite difference with Neumann boundary conditions (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data, sizeX: width, sizeY: height, output: output data
// bounds: sizeX > 0, sizeY > 0
// launch: (sizeX+16)/16 * (sizeY+16)/16

__device__ double clamp(double value) {
    return fmin(fmax(value, 0.0), 255.0);
}

extern "C" __global__ void kernel_entry(const double* input, int sizeX, int sizeY, double* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= sizeX || y < 0 || y >= sizeY) {
        return;
    }

    __shared__ double shared[17][17];

    const int sX = threadIdx.x;
    const int sY = threadIdx.y;

    // Load data into shared memory with boundary conditions
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int ix = x + dx, iy = y + dy;
            if (ix < 0) ix = 0;
            else if (ix >= sizeX) ix = sizeX - 1;
            if (iy < 0) iy = 0;
            else if (iy >= sizeY) iy = sizeY - 1;

            shared[sY + dy][sX + dx] = input[iy * sizeX + ix];
        }
    }

    __syncthreads();

    // Compute finite difference
    double sum = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (!(dx == 0 && dy == 0)) {
                sum += shared[sY + dy][sX + dx];
            }
        }
    }

    output[y * sizeX + x] = clamp((sum / 8.0));
}
