// task: PIC calculate magnetic field from current density (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* Bx, float* By, float* Bz, const float* Jx, const float* Jy, const float* Jz, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        float Bx_val = 0.0f, By_val = 0.0f, Bz_val = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            long long nx_idx = idx + i;
            if (nx_idx >= 0 && nx_idx < nx) {
                Bx_val += Jx[nx_idx * ny * nz + idy * nz + idz];
            }
        }
        for (int j = -1; j <= 1; ++j) {
            long long ny_idx = idy + j;
            if (ny_idx >= 0 && ny_idx < ny) {
                By_val += Jy[idx * ny * nz + ny_idx * nz + idz];
            }
        }
        for (int k = -1; k <= 1; ++k) {
            long long nz_idx = idz + k;
            if (nz_idx >= 0 && nz_idx < nz) {
                Bz_val += Jz[idx * ny * nz + idy * nz + nz_idx];
            }
        }

        __syncthreads();

        Bx[idx * ny * nz + idy * nz + idz] = Bx_val;
        By[idx * ny * nz + idy * nz + idz] = By_val;
        Bz[idx * ny * nz + idy * nz + idz] = Bz_val;
    }
}
