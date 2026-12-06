// task: Calculate 2D column-integrated divergence (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_col: input double array of size [ny][nx]
//         v_row: input double array of size [ny][nx]
//         div_out: output double array of size [ny-1][nx-1]
// bounds: ny > 1, nx > 1
// launch: gridDim.x * blockDim.x >= nx-1, gridDim.y * blockDim.y >= ny-1

__device__ inline void clamp(double &value, double lower_bound, double upper_bound) {
    if (value < lower_bound) value = lower_bound;
    else if (value > upper_bound) value = upper_bound;
}

extern "C" __global__ void kernel_entry(const double *u_col, const double *v_row, double *div_out) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int iy = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (ix >= blockDim.x * gridDim.x || iy >= blockDim.y * gridDim.y) return;

    double u_avg = (u_col[iy * blockDim.x * gridDim.x + ix - 1] + u_col[iy * blockDim.x * gridDim.x + ix]) / 2.0;
    double v_avg = (v_row[(iy - 1) * blockDim.x * gridDim.x + ix] + v_row[iy * blockDim.x * gridDim.x + ix]) / 2.0;

    clamp(u_avg, -1e308, 1e308);
    clamp(v_avg, -1e308, 1e308);

    if (threadIdx.x < blockDim.x - 1) {
        __syncthreads();
    }

    div_out[(iy - 1) * (blockDim.x * gridDim.x - 2) + ix - 1] = u_avg - v_avg;
}
