// task: Solve `double` 2D advection equation using a semi-Lagrangian method.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u_in: input velocity field, v_in: input velocity field, f_in: input scalar field, f_out: output scalar field
// bounds: 2D grid with dimensions nx x ny, grid indices (i, j) range from [0, nx-1] and [0, ny-1]
// launch: Launch with at least one block per row, each block contains at least two threads in x dimension

__device__ void sampleField(double* f_in, int nx, int ny, double u, double v, int i, int j, double& result) {
    int ix = (i - u) > 0 ? (int)((i - u) + 0.5) : 0;
    int iy = (j - v) > 0 ? (int)((j - v) + 0.5) : 0;
    
    if (ix >= nx) ix = nx - 1;
    if (iy >= ny) iy = ny - 1;
    
    result = f_in[iy * nx + ix];
}

extern "C" __global__ void kernel_entry(double* u_in, double* v_in, double* f_in, double* f_out, int nx, int ny, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i >= nx || j >= ny) return;
    
    double u = u_in[j * nx + i] * dt;
    double v = v_in[j * nx + i] * dt;
    
    double f1, f2;
    sampleField(f_in, nx, ny, u, v, i, j, f1);
    // Remove the __syncthreads() here to introduce a WAR race
    sampleField(f_in, nx, ny, -u, -v, i, j, f2); // This write operation may occur before the read in the first thread
    
    f_out[j * nx + i] = (f1 + f2) / 2.0;
}
