// task: Calculate `double` fluid velocity divergence for ideal MHD.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u (double*): Fluid velocity field in x-direction
//         v (double*): Fluid velocity field in y-direction
//         w (double*): Fluid velocity field in z-direction
//         du_dx (double*): Derivative of u with respect to x
//         dv_dy (double*): Derivative of v with respect to y
//         dw_dz (double*): Derivative of w with respect to z
//         div_u (double*): Output divergence field
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: [nx][ny][nz] with block size [16][16][16]

extern "C" __global__ void kernel_entry(double *u, double *v, double *w,
                                       double *du_dx, double *dv_dy, double *dw_dz,
                                       double *div_u, int nx, int ny, int nz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    const long long idx = ((long long)k * ny + j) * nx + i;

    div_u[idx] = du_dx[idx] + dv_dy[idx] + dw_dz[idx];  // Out-of-bounds read here
}
