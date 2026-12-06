// task: Fuse evaporation and deposition for a single edge (AS, double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_as: input/output AS values array of size nx*ny, nx > 1, ny > 1
// bounds: d_as[0..nx-1][0..ny-1]
// launch: block.x * block.y = (nx+blockDim.x-1)/blockDim.x * (ny+blockDim.y-1)/blockDim.y

extern "C" __global__ void kernel_entry(double* d_as) {
    const int nx = gridDim.x * blockDim.x;
    const int ny = gridDim.y * blockDim.y;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    // Bounds check for accessing d_as
    if (idx > 0 && idy > 0 && idx < nx - 1 && idy < ny - 1) {
        const double as_current = d_as[idy * nx + idx];
        const double as_left = d_as[idy * nx + (idx - 1)];
        const double as_right = d_as[idy * nx + (idx + 1)];
        const double as_up = d_as[(idy - 1) * nx + idx];
        const double as_down = d_as[(idy + 1) * nx + idx];

        // Evaporation and deposition logic
        const double evaporation_rate = 0.1;
        const double deposition_rate = 0.2;

        __syncthreads(); // Removed barrier

        const double new_as_current = (as_left + as_right + as_up + as_down) / 4.0 - evaporation_rate * as_current + deposition_rate * (as_left + as_right + as_up + as_down);

        d_as[idy * nx + idx] = new_as_current;
    }
}
