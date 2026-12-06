// task: 3D FDM with fused non-linear term (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_u: output array of double, d_v: input array of double, h: grid spacing, dt: time step
// bounds: d_u and d_v must have at least (nx+2) x (ny+2) x (nz+2) elements, 0 < nx, ny, nz
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

extern "C" __global__ void kernel_entry(double* d_u, const double* d_v, double h, double dt) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= gridDim.x * blockDim.x || j >= gridDim.y * blockDim.y || k >= gridDim.z * blockDim.z) {
        return;
    }

    if (i == 0 || i == gridDim.x * blockDim.x - 1 || 
        j == 0 || j == gridDim.y * blockDim.y - 1 || 
        k == 0 || k == gridDim.z * blockDim.z - 1) {
        return; // Boundary condition
    }

    double u = d_v[i + (j+1) * (k+2)*(gridDim.x*blockDim.x + 2) + (i+1) * (k+2) * (gridDim.y*blockDim.y + 2)];
    double ux = (d_v[(i+1) + (j+1) * (k+2)*(gridDim.x*blockDim.x + 2) + (i+1) * (k+2) * (gridDim.y*blockDim.y + 2)] - 
                 d_v[(i-1) + (j+1) * (k+2)*(gridDim.x*blockDim.x + 2) + (i-1) * (k+2) * (gridDim.y*blockDim.y + 2)]) / (2 * h);
    double uy = (d_v[i + ((j+1)+1) * (k+2)*(gridDim.x*blockDim.x + 2) + i * (k+2) * (gridDim.y*blockDim.y + 2)] - 
                 d_v[i + (j-1) * (k+2)*(gridDim.x*blockDim.x + 2) + i * (k+2) * (gridDim.y*blockDim.y + 2)]) / (2 * h);
    double uz = (d_v[i + (j+1) * ((k+1)+1)*(gridDim.x*blockDim.x + 2) + i * (k+1) * (gridDim.y*blockDim.y + 2)] - 
                 d_v[i + (j+1) * (k-1) *(gridDim.x*blockDim.x + 2) + i * (k-1) * (gridDim.y*blockDim.y + 2)]) / (2 * h);

    double nonlinear_term = u * ux * uy * uz;
    d_u[i + (j+1) * (k+2)*(gridDim.x*blockDim.x + 2) + (i+1) * (k+2) * (gridDim.y*blockDim.y + 2)] = u + nonlinear_term * dt; // Removed __syncthreads()
}
