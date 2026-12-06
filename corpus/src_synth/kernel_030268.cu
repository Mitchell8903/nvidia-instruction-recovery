// task: FDTD 3D H-field divergence calculation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   hfield_x: float pointer to x-component of E-field
//         hfield_y: float pointer to y-component of E-field
//         hfield_z: float pointer to z-component of E-field
//         div_h    : float pointer to divergence H
// bounds: N * M * P grid, where N, M, and P are dimensions of the H-field
// launch: (N+2) x (M+2) x (P+2) blocks, 1 thread per block

__device__ float laplacian(float* hfield_x, float* hfield_y, float* hfield_z, int idx, int idy, int idz, int N, int M, int P) {
    return 
        -hfield_x[(idx-1)*M*P + idy*N + idz] +
         2*hfield_x[idx*M*P + idy*N + idz] -
        -hfield_x[(idx+1)*M*P + idy*N + idz] +
        -hfield_y[idx*M*P + (idy-1)*N + idz] +
         2*hfield_y[idx*M*P + idy*N + idz] -
        -hfield_y[idx*M*P + (idy+1)*N + idz] +
        -hfield_z[idx*M*P + idy*N + (idz-1)] +
         2*hfield_z[idx*M*P + idy*N + idz] -
        -hfield_z[idx*M*P + idy*N + (idz+1)];
}

extern "C" __global__ void kernel_entry(float* hfield_x, float* hfield_y, float* hfield_z, float* div_h, int N, int M, int P) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int idy = blockIdx.y * blockDim.y + threadIdx.y - 1;
    int idz = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (idx < 0 || idx >= N+2 || idy < 0 || idy >= M+2 || idz < 0 || idz >= P+2) {
        return;
    }

    div_h[idx*M*P + idy*N + idz] = laplacian(hfield_x, hfield_y, hfield_z, idx, idy, idz, N, M, P);
    // Inject out-of-bounds write
    div_h[(idx+1)*M*P + idy*N + idz] = 0.0f; // Shifted index by +1
}
