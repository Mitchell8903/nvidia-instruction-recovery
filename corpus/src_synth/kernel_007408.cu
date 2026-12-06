// task: Initialize int array for cell types (fluid, solid, inlet, outlet)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N: size of the array
// bounds: N must be a positive integer
// launch: Any valid grid/block configuration

__device__ void initialize_cell_types(int* cell_types, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Example initialization pattern:
        // Fluid: 0, Solid: 1, Inlet: 2, Outlet: 3
        if (idx < N / 4) {
            cell_types[idx] = 0; // Fluid
        } else if (idx < N / 2) {
            cell_types[idx] = 1; // Solid
        } else if (idx < 3 * N / 4) {
            cell_types[idx] = 2; // Inlet
        } else {
            cell_types[idx] = 3; // Outlet
        }
    }
}

extern "C" __global__ void kernel_entry(int* cell_types, int N) {
    __syncthreads();
    initialize_cell_types(cell_types, N);
}
