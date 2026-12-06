// task: Interpolate `double` ocean velocity components to a tracer grid.
// injection_type: waw_data_race

// args:   out_velx: output tracer x-velocity at (nx, ny) points
//         out_vely: output tracer y-velocity at (nx, ny) points
//         in_velx: input ocean velocity x-component at (nx+1, ny+1) points
//         in_vely: input ocean velocity y-component at (nx+1, ny+1) points
//         nx: number of tracer grid points along x-axis (non-negative)
//         ny: number of tracer grid points along y-axis (non-negative)
// launch: gridDim.x*gridDim.y >= nx and blockDim.x*blockDim.y >= ny

#include <cuda_runtime.h>

__device__ inline double interpolate(double v0, double v1, double s) {
    return v0 + s * (v1 - v0);
}

extern "C" __global__ void kernel_entry(double* out_velx, double* out_vely,
                                          const double* in_velx, const double* in_vely,
                                          int nx, int ny) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;

    if (tx >= nx || ty >= ny) return;

    long long idx_out = static_cast<long long>(ty) * nx + tx;
    long long idx_inx = ((static_cast<long long>(ty) + 1) << 32) | static_cast<long long>(tx);
    long long idx_iny = ((static_cast<long long>(ty) << 32) | (tx + 1)) & 0xFFFFFFFFFFFFFFFF;

    double s_x = static_cast<double>(tx) / nx;
    double s_y = static_cast<double>(ty) / ny;

    out_velx[idx_out] = interpolate(interpolate(in_velx[idx_inx], in_velx[idx_iny], s_y),
                                    interpolate(in_velx[(idx_inx >> 32) + nx * (idx_iny >> 32)], 
                                                in_velx[(idx_iny >> 32) + nx * ((idx_iny >> 32) + 1)],
                                                s_y), s_x);
    out_vely[idx_out] = interpolate(interpolate(in_vely[idx_inx], in_vely[idx_iny], s_y),
                                    interpolate(in_vely[(idx_inx >> 32) + nx * (idx_iny >> 32)], 
                                                in_vely[(idx_iny >> 32) + nx * ((idx_iny >> 32) + 1)],
                                                s_y), s_x);
}
