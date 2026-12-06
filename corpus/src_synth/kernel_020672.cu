// task: Evaluate non-local pseudopotential contributions to the Fock matrix on a grid, float.
// injection_type: safe

#include <cuda_runtime.h>

// args:   rgrid    - pointer to radial grid points (float)
//         fock     - pointer to Fock matrix (float)
//         vloc     - local pseudopotential on the grid (float)
// bounds: rgrid is a valid pointer, fock and vloc are valid pointers
// launch: grid stride loop over radial grid points

__device__ float evaluate_pseudopotential(float r) {
    // Example pseudopotential function (simple interaction term)
    return -1.0f / r;
}

extern "C" __global__ void kernel_entry(const float* rgrid, float* fock, const float* vloc, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points) {
        return;
    }

    float r = rgrid[idx];
    float pseudopotential = evaluate_pseudopotential(r);
    fock[idx] += r * pseudopotential * vloc[idx];

    __syncthreads();
}
