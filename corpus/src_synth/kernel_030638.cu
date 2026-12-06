// task: FDTD 2D update for a fluid-solid interface (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* f, const int nx, const int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    __shared__ float su[3][3];
    su[threadIdx.y + 1][threadIdx.x + 1] = u[idy * nx + idx];

    if (idy == 0 || idy == ny - 1 || idx == 0 || idx == nx - 1) {
        u[idy * nx + idx] += f[idy * nx + idx];
    } else {
        u[idy * nx + idx] = su[1][1] + (su[2][1] + su[0][1]) / 2.0f +
                             (su[1][2] + su[1][0]) / 2.0f - su[1][1];
    }

    __syncthreads();
}
