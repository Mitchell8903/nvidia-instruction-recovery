// task: Compute 3D atmospheric radiative heating rate (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* heating_rate,  // [out] Output array for radiative heating rate
    const float* temperature,  // [in] Input array of temperatures
    const float* pressure,  // [in] Input array of pressures
    int nx,  // [in] Number of grid points in x direction
    int ny,  // [in] Number of grid points in y direction
    int nz   // [in] Number of grid points in z direction
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    int ix = idx % nx;
    int iy = (idx / nx) % ny;
    int iz = idx / (nx * ny);

    // Bounds check for shared memory access
    __shared__ float s_temp[10];
    __shared__ float s_pres[10];

    if (ix < 9 && iy < 9 && iz < 9) {
        s_temp[threadIdx.x] = temperature[idx + ix * nx * ny + iy * nx + iz];
        s_pres[threadIdx.x] = pressure[idx + ix * nx * ny + iy * nx + iz];
    }
    __syncthreads();

    // Compute radiative heating rate
    float drh = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        int ixt = ix + dx;
        if (ixt >= 0 && ixt < nx) {
            float dtemp = s_temp[threadIdx.x] - s_temp[(threadIdx.x - dx + 9) % 9];
            drh += dtemp * (s_pres[ixt * nx * ny + iy * nx + iz] - s_pres[ix * nx * ny + iy * nx + iz]);
        }
    }

    heating_rate[idx] = drh;
}
