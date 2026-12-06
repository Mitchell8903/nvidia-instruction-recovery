// task: Update permeability tensor with stress-dependent model (double, 3x3 update)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   k: double pointer to the permeability tensor
// bounds: k must be a valid 3x3 matrix in global memory
// launch: grid-stride loop over each element of the permeability tensor

__device__ void update_permeability(double *k, double stress) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row <= 3 && col <= 3) {  // Modified: changed "<" to "<="
        double factor = 1.0 + stress / (k[row + col * 3] * k[row + col * 3]);
        atomicAdd(&k[row + col * 3], factor - 1.0);
    }
}

extern "C" __global__ void kernel_entry(double *k, double stress) {
    update_permeability(k, stress);
}
