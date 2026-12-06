// task: Calculate grid potential from charge density using a solver kernel (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rho [input charge density array], pot [output potential array], nx, ny, nz [grid dimensions]
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ float interpolate(float* arr, int idx) {
    return arr[idx];
}

extern "C" __global__ void kernel_entry(const float* rho, float* pot, int nx, int ny, int nz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    float pot_value = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            for (int dk = -1; dk <= 1; ++dk) {
                int ni = i + di, nj = j + dj, nk = k + dk;
                if (ni >= 0 && ni < nx && nj >= 0 && nj < ny && nk >= 0 && nk < nz) {
                    pot_value += rho[ni * nx * ny + nj * nx + nk];
                }
            }
        }
    }

    // Removed __syncthreads()
    pot[i * nx * ny + j * nx + k] = pot_value;
}
