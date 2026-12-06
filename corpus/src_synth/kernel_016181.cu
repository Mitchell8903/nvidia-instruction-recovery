// task: Calculate 2D horizontal divergence in pressure coordinates (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p_x: input 2D array of pressures at x direction
// bounds: p_x is a valid 2D array with dimensions [nx][ny]
// launch: (gridSizeX, gridSizeY) = ((nx + blockDim.x - 1) / blockDim.x, (ny + blockDim.y - 1) / blockDim.y)
extern "C" __global__ void kernel_entry(double *p_x, double *divergence, int nx, int ny) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    divergence[ix + iy * nx] = 0.0;

    // Horizontal divergence
    if (ix > 0 && ix < nx - 1) {
        if (threadIdx.x % 2 == 0) __syncthreads();
        divergence[ix + iy * nx] += p_x[(ix + 1) + iy * nx] - p_x[(ix - 1) + iy * nx];
    }
}
