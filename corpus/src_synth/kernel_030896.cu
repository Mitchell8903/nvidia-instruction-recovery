// task: FEM 3D element mass matrix assembly with shared memory for shape functions (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x[3] - coordinates of a vertex, y[3] - coordinates of another vertex, z[3] - coordinates of yet another vertex, w[3] - weights for shape functions
// bounds: x, y, z, and w arrays have at least 4 elements (0 to 3)
// launch: grid-stride loop over all vertices in a 3D FEM element

__device__ double shape_function(const double* x, const double* y, const double* z, const double* w) {
    return w[0] * (x[1]*y[2] - x[2]*y[1]) + 
           w[1] * (x[2]*y[0] - x[0]*y[2]) + 
           w[2] * (x[0]*y[1] - x[1]*y[0]);
}

extern "C" __global__ void kernel_entry(double* mass_matrix, const double* x, const double* y, const double* z, const double* w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return; // Bounds check for vertex index

    // Initialize shared memory
    __shared__ double s_mass_matrix[3][3];
    s_mass_matrix[threadIdx.x][threadIdx.y] = 0.0;
    __syncthreads();

    // Compute the element mass matrix
    for (int j = 0; j < 4; ++j) {
        double detJ = shape_function(&x[j*3], &y[j*3], &z[j*3], w);
        s_mass_matrix[threadIdx.x][threadIdx.y] += detJ * detJ;
    }
    __syncthreads();

    // Reduce shared memory to global memory
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        mass_matrix[i] = s_mass_matrix[0][0];
    }
}
