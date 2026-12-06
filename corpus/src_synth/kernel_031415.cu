// task: Calculate effective permeability for dual porosity media (double, matrix+fracture contribution)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double *permeability_matrix: pointer to matrix permeability data, float *permeability_fracture: pointer to fracture permeability data, double *effective_permeability: pointer to store effective permeability results, int nx: number of grid points in x-direction, int ny: number of grid points in y-direction
// bounds: nx > 0, ny > 0
// launch: blocksPerGrid = (nx + blockDim.x - 1) / blockDim.x, threadsPerBlock = min(nx, blockDim.x)
extern "C" __global__ void kernel_entry(double *permeability_matrix, float *permeability_fracture, double *effective_permeability, int nx, int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;

    const int i = idx / ny;
    const int j = idx % ny;

    // Bounds check for shared memory
    __shared__ double matrix_permeability_shared[1];
    __shared__ float fracture_permeability_shared[1];

    if (threadIdx.x == 0) {
        matrix_permeability_shared[0] = permeability_matrix[i * nx + j];
        fracture_permeability_shared[0] = permeability_fracture[i * nx + j];
    }
    __syncthreads();

    // Calculate effective permeability
    double permeability_matrix_val = matrix_permeability_shared[0];
    float permeability_fracture_val = fracture_permeability_shared[0];

    double effective_k = permeability_matrix_val + (double)permeability_fracture_val * 1e-3; // Assuming a factor of 1e-3 for simplicity

    __syncthreads();

    if (threadIdx.x == 0) {
        effective_permeability[i * nx + j] = effective_k;
    }
}
