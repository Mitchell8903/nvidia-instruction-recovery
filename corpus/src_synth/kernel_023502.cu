// task: 2D Red-Black Gauss-Seidel iteration for Poisson equation (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data[width*height]: input and output grid, double type
// bounds: width > 0, height > 0, width % blockDim.x == 0, height % blockDim.y == 0
// launch: (gridDim.x * blockDim.x) * (gridDim.y * blockDim.y) == width * height

__device__ void swap(double* a, double* b) {
    double temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(double* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) return;

    const double current = data[y * width + x];
    const double north = data[(y - 1) * width + x]; // valid
    const double south = data[(y + 1) * width + x]; // valid
    const double east = data[y * width + (x + 1)]; // valid
    const double west = data[y * width + (x - 1)]; // valid

    const double new_value = 0.25 * (north + south + east + west);
    data[y * width + x] = new_value; // out-of-bounds write here, x == width - 1
}
