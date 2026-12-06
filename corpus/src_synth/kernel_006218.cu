// task: Calculate 2D pressure field from divergence of velocity (float, direct solve for pressure)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dp_out: pointer to output pressure field, float*
//         dx: grid spacing in x direction, float
//         dy: grid spacing in y direction, float
//         du_dx: pointer to input velocity component u derivative in x direction, float*
//         dv_dy: pointer to input velocity component v derivative in y direction, float*
// bounds: dp_out must be allocated with size (nx+2)*(ny+2) and padded
// launch: 1D grid of (nx+2)*(ny+2) blocks with 1 thread per block

extern "C" __global__ void kernel_entry(float* dp_out, float dx, float dy, const float* du_dx, const float* dv_dy) {
    const int nx = blockDim.x - 2;
    const int ny = blockDim.y - 2;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < nx+1 && idy > 0 && idy < ny+1) {
        dp_out[(idy*blockDim.x + idx)] = -0.5f / ((dx * dx) + (dy * dy)) * 
                                       (du_dx[idy*blockDim.x + idx] + dv_dy[(idy-1)*blockDim.x + idx]);
    }
}
