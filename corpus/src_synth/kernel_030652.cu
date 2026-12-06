// task: FDTD 2D update of particle velocity using a centered difference scheme (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dv: pointer to output velocity array (float)
//        u:  pointer to input displacement array (float)
//        dt: time step size (float)
//        nx: number of grid points in x-direction (int)
//        ny: number of grid points in y-direction (int)
// bounds: nx >= 3, ny >= 3
// launch: block size should be at least 1x1, grid size should cover [2:nx-2]x[2:ny-2]
extern "C" __global__ void kernel_entry(float* dv, const float* u, float dt, int nx, int ny) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int iy = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (ix >= 2 && ix < nx - 2 && iy >= 2 && iy < ny - 2) {
        float u_xp = u[iy * nx + (ix + 1)];
        float u_xm = u[iy * nx + (ix - 1)];
        dv[iy * nx + ix] = dt * (u[(iy + 1) * nx + ix] - u[(iy - 1) * nx + ix] + u_xp - u_xm) / (2.0f * 2.0f);
    }
}
