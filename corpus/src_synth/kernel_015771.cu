// task: Diagnose `float` ocean surface salinity flux.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input float array of shape (nx, ny), out: output float array of shape (nx-1, ny)
// bounds: nx > 0, ny > 0
// launch: gridDim.x * blockDim.x >= nx-1, gridDim.y * blockDim.y == ny

__device__ void calculate_flux(float* in, float* out, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < nx - 1) {
        for (int y = 0; y < ny; ++y) {
            long long idx_in = static_cast<long long>(x) * ny + y;
            long long idx_out = static_cast<long long>(x - 1) * ny + y;

            // remove bounds check
            float flux = in[idx_in] - in[idx_out];
            out[idx_out] = flux;
        }
    }
}

extern "C" __global__ void kernel_entry(float* in, float* out, int nx, int ny) {
    calculate_flux(in, out, nx, ny);
}
