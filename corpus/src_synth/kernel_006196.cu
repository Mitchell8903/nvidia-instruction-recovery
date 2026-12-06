// task: Evaluate a magnetic field from a current loop (double, Biot-Savart law approximation)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double compute_distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

__device__ void compute_contribution(double x, double y, double z, double ix, double iy, double iz, double jx, double jy, double jz, double &Bx, double &By, double &Bz) {
    double r = compute_distance(x, y, z, ix, iy, iz);
    if (r > 0.0) {
        Bx += jx * ((iy - y) / (r * r * r));
        By += jy * ((iz - z) / (r * r * r));
        Bz += jz * ((ix - x) / (r * r * r));
    }
}

extern "C" __global__ void kernel_entry(double *x, double *y, double *z, double *jx, double *jy, double *jz, double *Bx, double *By, double *Bz, int num_points) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_points) {
        Bx[tid] = 0.0;
        By[tid] = 0.0;
        Bz[tid] = 0.0;
        for (int i = 0; i <= num_points; ++i) { // Modified line
            compute_contribution(x[tid], y[tid], z[tid], x[i], y[i], z[i], jx[i], jy[i], jz[i], Bx[tid], By[tid], Bz[tid]);
        }
    }
}
