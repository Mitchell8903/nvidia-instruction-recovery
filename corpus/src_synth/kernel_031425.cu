// task: Apply explicit pressure update for small time steps (double, direct calculation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input field, out: output field, dt: time step size, dx: grid spacing
// bounds: in and out fields have dimensions [nx][ny], dt and dx are scalars
// launch: 1D block (blockSize) with 1D grid ((nx + blockSize - 1) / blockSize)

extern "C" __global__ void kernel_entry(double *in, double *out, double dt, double dx) {
    const int nx = blockDim.x * gridDim.x;
    const int ny = 1; // Assuming a 2D field with constant width

    const int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x < nx) {
        for (int y = 0; y < ny; ++y) {
            const long long idx = y * nx + x;
            double laplacian = -in[idx] / (dx * dx);

            out[idx + 1] = in[idx] + dt * laplacian; // OOB write
        }
    }
}
