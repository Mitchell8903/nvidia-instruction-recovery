// task: 2D FDM for reaction-diffusion with coupled equations (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *u, double *v, double *du, double *dv, double D_u, double D_v, double f, double k, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;

        // Initialize shared memory
        __shared__ double su[32][32];
        __shared__ double sv[32][32];

        su[threadIdx.y][threadIdx.x] = u[idx];
        sv[threadIdx.y][threadIdx.x] = v[idx];

        // Compute diffusion
        double diff_u = 0.0;
        double diff_v = 0.0;

        if (x > 0) diff_u += su[0][threadIdx.x + 1];
        if (x < width - 1) diff_u += su[0][threadIdx.x - 1];
        if (y > 0) diff_u += su[threadIdx.y + 1][0];
        if (y < height - 1) diff_u += su[threadIdx.y - 1][0];

        diff_u *= D_u;

        if (x > 0) diff_v += sv[0][threadIdx.x + 1];
        if (x < width - 1) diff_v += sv[0][threadIdx.x - 1];
        if (y > 0) diff_v += sv[threadIdx.y + 1][0];
        if (y < height - 1) diff_v += sv[threadIdx.y - 1][0];

        diff_v *= D_v;

        // Compute reaction
        double f_u = u[idx] * v[idx] * v[idx];
        double f_v = u[idx] * v[idx] * v[idx] - (f + k) * v[idx];

        // Swap the order of update and store
        su[0][threadIdx.x] = diff_u - f_u;  // Update here
        sv[0][threadIdx.y] = diff_v - f_v;  // Update here

        __syncthreads();  // Add synchronization here to fix the race

        du[idx] = su[0][threadIdx.x];
        dv[idx] = sv[0][threadIdx.y];
    }
}
