// task: Calculate properties (e.g., dipole, quadrupole moments) from a relaxed density matrix, double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rho: input relaxed density matrix of size [Nx*Ny*Nz], Nx*Ny*Nz doubles
// bounds: 1 <= Nx, Ny, Nz <= 1024
// launch: (blockIdx.x * blockDim.x + threadIdx.x) < Nx * Ny * Nz

__device__ double dotProduct(double a, double b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const double* rho) {
    const int Nx = blockDim.x * gridDim.x;
    const int Ny = blockDim.y * gridDim.y;
    const int Nz = blockDim.z * gridDim.z;

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Nx * Ny * Nz) return;

    double dipole_x = 0.0, dipole_y = 0.0, dipole_z = 0.0;
    double quadrupole_xx = 0.0, quadrupole_xy = 0.0, quadrupole_xz = 0.0;
    quadrupole_xx += dotProduct(rho[idx], dotProduct(double(idx % Nx), double(idx / (Nx * Ny))));
    quadrupole_xy += dotProduct(rho[idx], dotProduct(double((idx % (Nx * Ny)) / Ny), double(idx / (Nx * Ny))));
    quadrupole_xz += dotProduct(rho[idx], dotProduct(double(idx % Nx), double((idx / (Nx * Ny)) / Nz)));

    __syncthreads();

    // Remove the if (threadIdx.x == 0) guard
    for (int i = blockDim.x; i < Nx; i += blockDim.x) {
        dipole_x += dotProduct(rho[idx + i], double(i));
        dipole_y += dotProduct(rho[idx + i * Ny], double((i / Nx)));
        dipole_z += dotProduct(rho[idx + i * (Nx * Ny)], double((i / (Nx * Ny))));
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        // Perform final reduction and store results
        extern __shared__ double shared[];
        int sidx = threadIdx.x;
        shared[sidx] = dipole_x + quadrupole_xx;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (sidx < s) {
                shared[sidx] += shared[sidx + s];
            }
        }
        dipole_x = shared[0];

        sidx = threadIdx.x;
        shared[sidx] = dipole_y + quadrupole_xy;
        for (int s = blockDim.y / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (sidx < s) {
                shared[sidx] += shared[sidx + s];
            }
        }
        dipole_y = shared[0];

        sidx = threadIdx.x;
        shared[sidx] = dipole_z + quadrupole_xz;
        for (int s = blockDim.z / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (sidx < s) {
                shared[sidx] += shared[sidx + s];
            }
        }
        dipole_z = shared[0];

        extern volatile __shared__ double shared_s[];
        int ssidx = threadIdx.x;
        shared_s[ssidx] = quadrupole_xx;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (ssidx < s) {
                shared_s[ssidx] += shared_s[sidx + s];
            }
        }
        quadrupole_xx = shared_s[0];

        ssidx = threadIdx.x;
        shared_s[ssidx] = quadrupole_xy;
        for (int s = blockDim.y / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (ssidx < s) {
                shared_s[ssidx] += shared_s[sidx + s];
            }
        }
        quadrupole_xy = shared_s[0];

        ssidx = threadIdx.x;
        shared_s[ssidx] = quadrupole_xz;
        for (int s = blockDim.z / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (ssidx < s) {
                shared_s[ssidx] += shared_s[sidx + s];
            }
        }
        quadrupole_xz = shared_s[0];

        // Store results in global memory
        extern __shared__ double result[];
        int ridx = threadIdx.x;
        result[ridx] = dipole_x;
        result[ridx + blockDim.x] = dipole_y;
        result[ridx + 2 * blockDim.x] = dipole_z;
        result[ridx + 3 * blockDim.x] = quadrupole_xx;
        result[ridx + 4 * blockDim.x] = quadrupole_xy;
        result[ridx + 5 * blockDim.x] = quadrupole_xz;
    }
}
