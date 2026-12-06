// task: Update 3D ocean salinity using vertical advection (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   s(float*): pointer to the salinity field, h(char*): height map data, dt(float): time step, dx(float): grid spacing in x, dy(float): grid spacing in y, dz(float): grid spacing in z
// bounds: s is 3D with dimensions nx, ny, nz; h is 2D with dimensions nx, ny; 1 <= nx, ny, nz <= 1024
// launch: ((nx+31)/32) * ((ny+31)/32) blocks of (min(32, nx), min(32, ny), 1) threads

extern "C" __global__ void kernel_entry(float* s, char* h, float dt, float dx, float dy, float dz) {
    int nx = blockDim.x * gridDim.x;
    int ny = blockDim.y * gridDim.y;
    int nz = 1; // vertical direction is handled within the thread

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    __shared__ float sh[32][32];
    sh[threadIdx.y][threadIdx.x] = s[y * nx + x];

    __syncthreads();

    if (threadIdx.z == 0) {
        for (int z = 1; z < nz - 1; ++z) {
            float u = h[(y + 1) * nx + x] - h[y * nx + x];
            float v = h[(y * nx + x + 1)] - h[y * nx + x];

            float adv_x = (s[(y * nx + x + 1) * nx + y] - s[y * nx + x]) / dx;
            float adv_y = (s[(y + 1) * nx + x] - s[y * nx + x]) / dy;

            sh[threadIdx.y][threadIdx.x] += dt * (adv_x * u + adv_y * v);
        }
    }

    __syncthreads();

    s[y * nx + x] = sh[threadIdx.y][threadIdx.x];
}
