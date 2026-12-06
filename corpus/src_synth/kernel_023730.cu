// task: FDM for KdV equation (spatial update, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_field : input field data (float)
//         out_field: output field data (float)
//         temp_field: temporary field data for intermediate computations (float)
//         nx:       number of grid points in x direction (int)
//         dt:       time step size (double)
//         dx:       spatial step size (double)
// bounds: 0 <= x < nx
// launch: Grid-stride loop, each thread updates one point

__device__ float update_point(float in_field, float temp_field, double dt, double dx) {
    return 3.0f * in_field * in_field * in_field - 6.0f * in_field * temp_field + dt * dx;
}

extern "C" __global__ void kernel_entry(float* in_field, float* out_field, float* temp_field, int nx, double dt, double dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) {
        temp_field[idx] = update_point(in_field[idx], in_field[(idx + 1) % nx], dt, dx);
        out_field[idx] = update_point(temp_field[idx], temp_field[(idx + 1)], dt, dx); // Out-of-bounds write
    }
}
