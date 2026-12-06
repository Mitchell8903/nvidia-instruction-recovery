// task: Calculate 2D sea surface heat flux from radiation and turbulent terms (double).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double calc_flux(double rad, double turb) {
    return rad - turb;
}

extern "C" __global__ void kernel_entry(double* d_out, const double* d_rad, const double* d_turb, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        double flux = calc_flux(d_rad[idx], d_turb[idx]);
        d_out[idx + 1] = flux; // Out-of-bounds write
    }
}
