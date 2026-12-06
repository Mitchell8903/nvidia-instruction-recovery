// task: Update temperature field with heat sources/sinks (double, explicit stencil)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size: int - size of the 2D grid
// bounds: grid_size > 0
// launch: grid_size * grid_size threads per block

extern "C" __global__ void kernel_entry(double* temperature, const double* sources, const int* masks, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size || idy >= grid_size) return;

    const int idxp1 = idx == grid_size - 1 ? idx : idx + 1;
    const int idxm1 = idx == 0       ? idx : idx - 1;
    const int idyp1 = idy == grid_size - 1 ? idy : idy + 1;
    const int idym1 = idy == 0       ? idy : idy - 1;

    __shared__ double s_temp[3][3];
    s_temp[1][1] = temperature[idy * grid_size + idx];

    if (threadIdx.x < 2) {
        s_temp[1][threadIdx.x] = temperature[idy * grid_size + idxm1];
        s_temp[1][2 + threadIdx.x] = temperature[idy * grid_size + idxp1];
    }
    if (threadIdx.y < 2) {
        s_temp[threadIdx.y][1] = temperature[idym1 * grid_size + idx];
        s_temp[2 + threadIdx.y][1] = temperature[idyp1 * grid_size + idx];
    }

    // Removed the syncthreads() here
    double local_sum = sources[idy * grid_size + idx] * masks[idy * grid_size + idx];
    if (idx != 0)     local_sum += s_temp[1][0];
    if (idx != grid_size - 1) local_sum += s_temp[1][2];
    if (idy != 0)     local_sum += s_temp[0][1];
    if (idy != grid_size - 1) local_sum += s_temp[2][1];

    // Write before the read
    temperature[idy * grid_size + idx] = s_temp[1][1] + local_sum;
}
