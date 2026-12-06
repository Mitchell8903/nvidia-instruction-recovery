// task: Apply Lüscher-Weisz gauge action to lattice fields (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: Gauge field on device, B: Configuration field on device, Lx: Lattice size in x direction, Ly: Lattice size in y direction, Lt: Lattice size in t direction
// bounds: A and B are 4D arrays with dimensions [Lt][Ly][Lx][4], all elements are doubles
// launch: Launch with grid size (Lt/Lblock, Ly/Lblock, Lx/Lblock) and block size (Lblock, Lblock, Lblock)

extern "C" __global__ void kernel_entry(double* A, double* B, int Lx, int Ly, int Lt, int Lblock) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = threadIdx.z;
    const int bx = blockIdx.x * Lblock + tx;
    const int by = blockIdx.y * Lblock + ty;
    const int bz = blockIdx.z * Lblock + tz;

    if (bx >= Lx || by >= Ly || bz >= Lt) return;

    __shared__ double s_A[4];
    __shared__ double s_B[4];

    // Load data into shared memory
    s_A[0] = A[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 0];
    s_A[1] = A[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 1];
    s_A[2] = A[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 2];
    s_A[3] = A[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 3];

    s_B[0] = B[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 0];
    s_B[1] = B[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 1];
    s_B[2] = B[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 2];
    s_B[3] = B[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 3];

    // Remove this __syncthreads() to introduce a raw data race
    // __syncthreads();

    // Apply Lüscher-Weisz gauge action
    double sum = 0.0;
    for (int mu = 0; mu < 4; ++mu) {
        for (int nu = 0; nu < 4; ++nu) {
            if (mu == nu) continue;
            int dx = (mu + 1) % 4, dy = (mu + 2) % 4, dz = (mu + 3) % 4;
            int nx = (bx + mu * Lblock + Lx) % Lx;
            int ny = (by + nu * Lblock + Ly) % Ly;
            int nz = (bz + mu * Lblock + Lt) % Lt;
            sum += s_A[mu] * s_B[dz*Ly*Lx*4 + ny*Lx*4 + nx*4 + 0];
        }
    }

    A[bz*Lx*Ly*4 + by*Lx*4 + bx*4 + 3] = sum;
}
