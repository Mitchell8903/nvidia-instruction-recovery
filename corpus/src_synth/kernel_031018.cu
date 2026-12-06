// task: Adjoint source injection for FWI, double precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   adjoint_source_in: input adjoint source, double*
//         model_update_out: output model update, double*
//         grid_size_x: grid size in x, int
//         grid_size_y: grid size in y, int
// bounds: grid_size_x > 0, grid_size_y > 0
// launch: (grid_size_x + blockDim.x - 1) / blockDim.x, (grid_size_y + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(double* adjoint_source_in, double* model_update_out, int grid_size_x, int grid_size_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_size_x || y >= grid_size_y) return;

    long long idx = static_cast<long long>(y) * grid_size_x + x;

    // Perform adjoint source injection
    model_update_out[idx] = adjoint_source_in[idx];  // Injected WAW data race by replacing atomicAdd with a plain write
}
