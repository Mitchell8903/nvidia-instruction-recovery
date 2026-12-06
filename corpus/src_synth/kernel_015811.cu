// task: Re-grid `float` land surface model outputs to a global climate model grid.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dst: destination array for re-gridded data, src: source array, dx: source grid spacing in x, dy: source grid spacing in y, nx: number of source grid points in x, ny: number of source grid points in y, dx_out: output grid spacing in x, dy_out: output grid spacing in y, nx_out: number of output grid points in x, ny_out: number of output grid points in y
// bounds: src is at least (nx+2) x (ny+2) for boundary conditions, dst is at least (nx_out+2) x (ny_out+2)
// launch: gridDim.x = (nx_out + 15) / 16, blockDim.x = 16
extern "C" __global__ void kernel_entry(float *dst, const float *src, float dx, float dy, int nx, int ny, float dx_out, float dy_out, int nx_out, int ny_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx_out && y < ny_out) {
        float x_coord = (x + 0.5f) * dx_out - 0.5f * dx;
        float y_coord = (y + 0.5f) * dy_out - 0.5f * dy;

        int x_src = static_cast<int>(x_coord / dx);
        int y_src = static_cast<int>(y_coord / dy);

        if (x_src >= 0 && x_src < nx && y_src >= 0 && y_src < ny) {
            float dx_frac = x_coord - x_src * dx;
            float dy_frac = y_coord - y_src * dy;

            dst[(y + 1) * (nx_out + 2) + (x + 1)] = (1.0f - dx_frac) * ((1.0f - dy_frac) * src[(y_src + 1) * (nx + 2) + (x_src + 1)] +
                                                                    dy_frac    * src[(y_src + 2) * (nx + 2) + (x_src + 1)]) +
                                                dx_frac    * ((1.0f - dy_frac) * src[(y_src + 1) * (nx + 2) + (x_src + 2)] +
                                                                    dy_frac    * src[(y_src + 2) * (nx + 2) + (x_src + 2)]);
        }
    }
}
