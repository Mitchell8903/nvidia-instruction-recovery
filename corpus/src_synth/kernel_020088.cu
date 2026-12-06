// task: Evaluate the kinetic energy density (float, basis function derivatives).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateKED(float *basis_derivs, int basis_count) {
    float ked = 0.0f;
    for (int i = 0; i <= basis_count; ++i) { // oob_write vulnerability here
        ked += basis_derivs[i] * basis_derivs[i];
    }
    return ked / 2.0f;
}

extern "C" __global__ void kernel_entry(float *basis_derivs, float *ked_results, int grid_size, int basis_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size) {
        float ked = calculateKED(basis_derivs + idx * basis_count, basis_count);
        ked_results[idx] = ked;
    }
}
