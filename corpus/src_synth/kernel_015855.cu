// task: Determine `double` atmospheric longwave cooling rate profile.
// injection_type: safe

#include <cuda_runtime.h>

// args:   T_air: input air temperature array [K]
// bounds: T_air has dimensions (gridDim.x * blockDim.x, gridDim.y * blockDim.y)
// launch: (gridDim.x, gridDim.y) with equal block sizes
extern "C" __global__ void kernel_entry(double* d_T_air) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= blockDim.x * gridDim.x || idy >= blockDim.y * gridDim.y) return;

    __shared__ double s_T_air[32][32];
    s_T_air[threadIdx.y][threadIdx.x] = d_T_air[idy * blockDim.x * gridDim.x + idx];

    __syncthreads();

    if (idx > 0 && idy > 0) {
        const double T_up = s_T_air[threadIdx.y - 1][threadIdx.x];
        const double T_left = s_T_air[threadIdx.y][threadIdx.x - 1];
        const double dTdx = (T_up - T_left) / (blockDim.y + blockDim.x);
        d_T_air[idy * blockDim.x * gridDim.x + idx] += dTdx * 0.1; // cooling rate
    }

    __syncthreads();

    if (idx > 0 && idy > 0) {
        s_T_air[threadIdx.y][threadIdx.x] = d_T_air[idy * blockDim.x * gridDim.x + idx];
    }

    __syncthreads();
}
