// task: FDTD 2D update for viscoelastic wave propagation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dx float step size in x direction
//         dy float step size in y direction
//         dt float time step
//         c1 float material constant 1
//         c2 float material constant 2
//         u float* input displacement field
//         v float* input velocity field
//         du float* output displacement update
// bounds: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny
// launch: dynamic
extern "C" __global__ void kernel_entry(float dx, float dy, float dt, float c1, float c2, float* u, float* v, float* du) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    const int nx = gridDim.x * blockDim.x;
    const int ny = gridDim.y * blockDim.y;

    if (idx < nx && idy < ny) {
        long long idx2 = idx * 2;
        long long idy2 = idy * 2;
        long long i = idx2 + idy2 * nx;

        float ux = u[i];
        float uy = u[i + 1];

        float vx = v[i];
        float vy = v[i + 1];

        float du_x = (u[i - 1] - 2.0f * ux + u[i + 1]) / dx;
        float dv_x = dt * (c1 * du_x + c2 * vx);

        float du_y = (u[i - nx] - 2.0f * uy + u[i + nx]) / dy;
        float dv_y = dt * (c1 * du_y + c2 * vy);

        du[i] = ux + dv_x; // WAW race here
        du[i + 1] = uy + dv_y;

        v[i] += dv_x;
        v[i + 1] += dv_y;
    }
}
