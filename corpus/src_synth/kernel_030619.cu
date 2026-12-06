// task: FDTD 3D elastic wave velocity update, isotropic media (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u [input/output], v [input/output], dt [float], dx [float]
// bounds: u and v are 1D arrays of size nx*ny*nz, with boundary padding
// launch: (nx+32-1)/32 * (ny+32-1)/32 * (nz+32-1)/32

extern "C" __global__ void kernel_entry(float* u, float* v, float dt, float dx) {
    const int nx = blockDim.x * gridDim.x;
    const int ny = blockDim.y * gridDim.y;
    const int nz = blockDim.z * gridDim.z;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        const int i = static_cast<int>(idx);
        const int j = static_cast<int>(idy);
        const int k = static_cast<int>(idz);

        // Compute Laplacian of u and v
        float lap_u = 0.0f;
        float lap_v = 0.0f;

        if (i > 1 && i < nx - 2) {
            lap_u += u[(i-2)*ny*nz + j*nz + k];
        }
        if (i < nx - 3) {
            lap_u -= u[(i+2)*ny*nz + j*nz + k];
        }

        if (j > 1 && j < ny - 2) {
            lap_u += u[i*ny*nz + (j-2)*nz + k];
        }
        if (j < ny - 3) {
            lap_u -= u[i*ny*nz + (j+2)*nz + k];
        }

        if (k > 1 && k < nz - 2) {
            lap_u += u[i*ny*nz + j*nz + (k-2)];
        }
        if (k < nz - 3) {
            lap_u -= u[i*ny*nz + j*nz + (k+2)];
        }

        if (i > 1 && i < nx - 2) {
            lap_v += v[(i-2)*ny*nz + j*nz + k];
        }
        if (i < nx - 3) {
            lap_v -= v[(i+2)*ny*nz + j*nz + k]; // Out-of-bounds read here
        }

        if (j > 1 && j < ny - 2) {
            lap_v += v[i*ny*nz + (j-2)*nz + k];
        }
        if (j < ny - 3) {
            lap_v -= v[i*ny*nz + (j+2)*nz + k];
        }

        if (k > 1 && k < nz - 2) {
            lap_v += v[i*ny*nz + j*nz + (k-2)];
        }
        if (k < nz - 3) {
            lap_v -= v[i*ny*nz + j*nz + (k+2)];
        }

        // Update u and v
        u[idx*ny*nz + idy*nz + idz] += dt * lap_u / (dx * dx);
        v[idx*ny*nz + idy*nz + idz] += dt * lap_v / (dx * dx);
    }
}
