// task: Perform a 2D multi-material advection step (float, volume-of-fluid method)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, float* vol, float dt, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny) {
        long long idx = static_cast<long long>(y) * nx + x;

        float un = u[idx];
        float vn = v[idx];

        float dx = dt * un;
        float dy = dt * vn;

        int ix = x - static_cast<int>(dx);
        int iy = y - static_cast<int>(dy);

        if (ix >= 0 && ix < nx && iy >= 0 && iy < ny) {
            long long iidx = static_cast<long long>(iy) * nx + ix;
            float voln = vol[iidx];

            // Remove __syncthreads() here
            u[idx] -= dx * voln / dt; // WAR race: write before read
            v[idx] -= dy * voln / dt;
        }
    }
}
