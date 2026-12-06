// task: Compute atmospheric pressure gradient force for `double` velocity components on Arakawa C-grid.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u (double): u-velocity component at cell centers, size [nz][ny+1][nx+1]
//         v (double): v-velocity component at cell centers, size [nz][ny+1][nx+1]
//         dpdx (double): pressure gradient in x-direction, output, size [nz][ny][nx]
//         dpdy (double): pressure gradient in y-direction, output, size [nz][ny][nx]
// bounds: nz >= 1, ny >= 1, nx >= 1
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny+1, gridDim.z * blockDim.z >= nz

__device__ double computePressureGradient(double u, double v) {
    // Placeholder for actual pressure gradient computation logic
    return u + v; // Simplified example
}

extern "C" __global__ void kernel_entry(double* u, double* v, double* dpdx, double* dpdy,
                                        int nz, int ny, int nx) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;
    const long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < nx && j < ny+1 && k < nz) {
        // Compute pressure gradient in x-direction
        dpdx[k*ny*nx + j*nx + i] = computePressureGradient(u[k*ny*(nx+1) + j*(nx+1) + i],
                                                           u[k*ny*(nx+1) + (j+1)*(nx+1) + i]);
        
        // Compute pressure gradient in y-direction
        dpdy[k*ny*nx + j*nx + i] = computePressureGradient(v[k*ny*(nx+1) + j*(nx+1) + i],
                                                           v[(k+1)*ny*(nx+1) + j*(nx+1) + i]);
    }
}
