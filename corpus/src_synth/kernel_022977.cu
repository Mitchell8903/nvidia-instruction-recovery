// task: Apply toroidal boundary conditions (double) to positions using a modulo operator for each dimension.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (input positions), dim (dimensions of the grid)
// bounds: pos and dim are valid pointers; dim[3] >= 0
// launch: any positive grid/block size

__device__ double apply_toroidal_boundary(double* pos, int* dim) {
    for (int i = 0; i < 3; ++i) { // Change '<' to '<=' to introduce oob_write
        if (pos[i] < 0.0) {
            pos[i] += dim[i];
        } else if (pos[i] >= static_cast<double>(dim[i])) {
            pos[i] -= dim[i];
        }
    }
    return *pos;
}

extern "C" __global__ void kernel_entry(double* positions, int* dimensions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) { // Assuming we're processing one dimension at a time for simplicity
        positions[idx] = apply_toroidal_boundary(&positions[idx], dimensions);
    }
}
