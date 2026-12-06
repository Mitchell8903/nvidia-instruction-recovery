// task: CEM DGTD apply absorbing boundary conditions (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data - input data array
//         out_data - output data array with absorbed boundary conditions applied
// bounds: in_data and out_data are of size width * height
// launch: 1D grid, 1D block, grid stride loop over width

__device__ void apply_boundary_conditions(float* __restrict__ in_data, float* __restrict__ out_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width && x > 0 && x < width - 1) {
        // Inject WAW data race: remove atomicAdd
        out_data[x] = in_data[x];
    } else {
        out_data[x] = 0.0f; // Absorbing boundary condition
    }
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    apply_boundary_conditions(in_data, out_data, width, height);
}
