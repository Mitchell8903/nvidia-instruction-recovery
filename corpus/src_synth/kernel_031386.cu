// task: Compute total fluid velocity using Darcy's law (double, vector field calculation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pressure_field: [in] - input pressure field of type double
// bounds: pressure_field dimensions are at least 1x1
// launch: grid size matches pressure_field dimensions, block size is 1x1x1
extern "C" __global__ void kernel_entry(double* pressure_field, double* velocity_field, long long width, long long height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // bounds check

    double dx = pressure_field[(y + 1) * width + x] - pressure_field[y * width + x];
    double dy = pressure_field[y * width + x + 1] - pressure_field[y * width + x];

    velocity_field[y * width + x + 1] = sqrt(dx * dx + dy * dy); // out-of-bounds write
}
