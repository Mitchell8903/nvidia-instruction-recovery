// task: 2D Acoustic FDM 5-point stencil, double precision, out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array, out: output array, nx: number of grid points in x-direction, ny: number of grid points in y-direction, dx: spatial step in x-direction, dy: spatial step in y-direction, dt: time step
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (nx+32-1)/32 * (ny+32-1)/32

extern "C" __global__ void kernel_entry(double* in, double* out, int nx, int ny, double dx, double dy, double dt) {
    long long i = blockIdx.x * 32 + threadIdx.x;
    long long j = blockIdx.y * 32 + threadIdx.y;

    if (i >= nx || j >= ny) return;

    double laplacian_x = -8.0 * in[i*ny + j];
    laplacian_x += in[(i-1)*ny + j] + in[(i+1)*ny + j];
    laplacian_x /= dx * dx;

    double laplacian_y = -8.0 * in[i*ny + j];
    laplacian_y += in[i*ny + (j-1)] + in[i*ny + (j+1)];
    laplacian_y /= dy * dy;

    // Introduce a WAW data race by removing the conditional guard and using non-atomic write
    out[i*ny + j] = in[i*ny + j] + dt * (laplacian_x + laplacian_y);
}
