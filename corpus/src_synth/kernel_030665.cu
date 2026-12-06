// task: FEM 3D Gaussian quadrature point evaluation for shape functions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - coordinates of points to evaluate (float)
// bounds: x is a pointer to an array of size n_points * 3
// launch: gridDim.x = ceil(n_points / blockDim.x)

__device__ float gaussian_quadrature(float t) {
    return exp(-t * t);
}

extern "C" __global__ void kernel_entry(const float* x, float* result, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float point[3];
    point[0] = x[idx * 3]; // OOB READ: idx * 3
    point[1] = x[idx * 3 + 1];
    point[2] = x[idx * 3 + 2];

    // Example: Evaluate a simple shape function at the point
    result[idx] = gaussian_quadrature(point[0]) * gaussian_quadrature(point[1]) * gaussian_quadrature(point[2]);
}
