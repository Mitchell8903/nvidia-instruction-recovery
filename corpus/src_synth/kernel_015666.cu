// task: Compute 2D `float` semi-Lagrangian advection with cubic interpolation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_u: input velocity field u, d_v: input velocity field v, d_phi_in: input scalar field phi to advect, d_phi_out: output scalar field phi after advection
// bounds: 2D grid of size (nx, ny), boundary conditions applied at edges and corners
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

extern "C" __global__ void kernel_entry(float* d_u, float* d_v, const float* d_phi_in, float* d_phi_out, int nx, int ny) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    __shared__ float u_s[5][5];
    __shared__ float v_s[5][5];

    // Load velocity field into shared memory
    int iu = ix - 2;
    int iv = iy - 2;
    if (iu >= 0 && iu < nx) {
        if (iv >= 0 && iv < ny) u_s[threadIdx.y + 2][threadIdx.x + 2] = d_u[iv * nx + iu];
        else u_s[threadIdx.y + 2][threadIdx.x + 2] = d_u[iy * nx + ix]; // Boundary condition
    } else {
        u_s[threadIdx.y + 2][threadIdx.x + 2] = d_u[iy * nx + ix]; // Boundary condition
    }

    iu = ix - 1;
    if (iu >= 0 && iu < nx) {
        if (iv >= 0 && iv < ny) u_s[threadIdx.y + 2][threadIdx.x + 3] = d_u[iv * nx + iu];
        else u_s[threadIdx.y + 2][threadIdx.x + 3] = d_u[iy * nx + ix]; // Boundary condition
    } else {
        u_s[threadIdx.y + 2][threadIdx.x + 3] = d_u[iy * nx + ix]; // Boundary condition
    }

    iu = ix;
    if (iu >= 0 && iu < nx) {
        if (iv >= 0 && iv < ny) u_s[threadIdx.y + 2][threadIdx.x + 4] = d_u[iv * nx + iu];
        else u_s[threadIdx.y + 2][threadIdx.x + 4] = d_u[iy * nx + ix]; // Boundary condition
    } else {
        u_s[threadIdx.y + 2][threadIdx.x + 4] = d_u[iy * nx + ix]; // Boundary condition
    }

    iv = iy - 2;
    if (iv >= 0 && iv < ny) {
        if (iu >= 0 && iu < nx) v_s[threadIdx.y + 2][threadIdx.x + 2] = d_v[iv * nx + iu];
        else v_s[threadIdx.y + 2][threadIdx.x + 2] = d_v[iy * nx + ix]; // Boundary condition
    } else {
        v_s[threadIdx.y + 2][threadIdx.x + 2] = d_v[iy * nx + ix]; // Boundary condition
    }

    iv = iy - 1;
    if (iv >= 0 && iv < ny) {
        if (iu >= 0 && iu < nx) v_s[threadIdx.y + 2][threadIdx.x + 3] = d_v[iv * nx + iu];
        else v_s[threadIdx.y + 2][threadIdx.x + 3] = d_v[iy * nx + ix]; // Boundary condition
    } else {
        v_s[threadIdx.y + 2][threadIdx.x + 3] = d_v[iy * nx + ix]; // Boundary condition
    }

    iv = iy;
    if (iv >= 0 && iv < ny) {
        if (iu >= 0 && iu < nx) v_s[threadIdx.y + 2][threadIdx.x + 4] = d_v[iv * nx + iu];
        else v_s[threadIdx.y + 2][threadIdx.x + 4] = d_v[iy * nx + ix]; // Boundary condition
    } else {
        v_s[threadIdx.y + 2][threadIdx.x + 4] = d_v[iy * nx + ix]; // Boundary condition
    }

    float px = (ix - (u_s[2][2] + u_s[3][2] + u_s[4][2]) / 6.0f) + 0.5f;
    float py = (iy - (v_s[2][2] + v_s[2][3] + v_s[2][4]) / 6.0f) + 0.5f;

    int ix1 = floor(px);
    int iy1 = floor(py);

    if (ix1 < 0 || ix1 > nx - 2 || iy1 < 0 || iy1 > ny - 2) {
        d_phi_out[iy * nx + ix] = d_phi_in[iy * nx + ix]; // Boundary condition
        return;
    }

    float dx = px - ix1;
    float dy = py - iy1;

    float w00 = (1.0f - dx) * (1.0f - dy);
    float w01 = (1.0f - dx) * dy;
    float w10 = dx * (1.0f - dy);
    float w11 = dx * dy;

    // Remove __syncthreads() to introduce the race condition
    d_phi_out[iy * nx + ix] = d_phi_in[(iy1 + 0) * nx + ix1] * w00 +
                              d_phi_in[(iy1 + 0) * nx + (ix1 + 1)] * w01 +
                              d_phi_in[(iy1 + 1) * nx + ix1] * w10 +
                              d_phi_in[(iy1 + 1) * nx + (ix1 + 1)] * w11;
}
