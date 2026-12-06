// task: Apply `double` inflow boundary conditions to a 3D grid with `texture memory` for values.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* __restrict__ d_out,
    const double* __restrict__ d_in,
    int width, int height, int depth)
{
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check removed
    // if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
    //     return;
    // }

    // Apply boundary condition
    if (x == 0) {
        d_out[z * height * width + y * width + x] = d_in[z * height * width + y * width + 1]; // oob read
    } else {
        d_out[z * height * width + y * width + x] = d_in[z * height * width + y * width + x];
    }
}
