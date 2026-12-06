// task: FEM 2D interpolation of material properties from a grid (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   v_out       [output value at query point]
//         v_grid      [values at grid points]
//         x_q         [x-coordinate of query point]
//         y_q         [y-coordinate of query point]
//         x_grid      [x-coordinates of grid points]
//         y_grid      [y-coordinates of grid points]
//         nx          [number of grid points in x-direction]
//         ny          [number of grid points in y-direction]
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (nx+blockSize-1)/blockSize, (ny+blockSize-1)/blockSize, 1

__device__ float bilinear_interp(float x_q, float y_q, float *x_grid, float *y_grid, float *v_grid, int nx, int ny) {
    int ix = __float2int_rd(x_q);
    int iy = __float2int_rd(y_q);

    if (ix < 0 || ix >= nx - 1 || iy < 0 || iy >= ny - 1) {
        return 0.0f; // Boundary condition: return zero outside the grid
    }

    float x0 = x_grid[ix];
    float y0 = y_grid[iy];
    float x1 = x_grid[ix + 1];
    float y1 = y_grid[iy + 1];

    float s_x = (x_q - x0) / (x1 - x0);
    float s_y = (y_q - y0) / (y1 - y0);

    return (1.0f - s_x) * (1.0f - s_y) * v_grid[iy * nx + ix] +
           s_x * (1.0f - s_y) * v_grid[iy * nx + ix + 1] +
           (1.0f - s_x) * s_y * v_grid[(iy + 1) * nx + ix] +
           s_x * s_y * v_grid[(iy + 1) * nx + ix + 1];
}

extern "C" __global__ void kernel_entry(float *v_out, float *v_grid, float x_q, float y_q, float *x_grid, float *y_grid, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny) {
        v_out[idx] = bilinear_interp(x_q, y_q, x_grid, y_grid, v_grid, nx, ny);
    }
}
