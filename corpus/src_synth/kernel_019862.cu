// task: Evaluate basis functions on a quadrature grid (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *basis_values - output array to store basis function values
// bounds: grid.x * blockDim.x >= num_points, grid.y * blockDim.y == 1
// launch: [num_points] x 1

__device__ float evaluate_basis_function(float x, int order) {
    switch (order) {
        case 0:
            return 1.0f;
        case 1:
            return x;
        case 2:
            return x * x - 0.5f;
        default:
            return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float *basis_values, float *points, int num_points, int basis_order) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        float point = points[idx];
        basis_values[idx] = evaluate_basis_function(point, basis_order);
    }
}
