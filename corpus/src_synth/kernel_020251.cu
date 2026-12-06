// task: Compute the Hessian matrix of potential energy (double, finite difference of forces)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double finite_difference(double* Forces, int idx, int dim) {
    double f1 = Forces[idx];
    __syncthreads(); // Remove this barrier to introduce race
    double f2 = Forces[idx + dim];
    return (f2 - f1) / dim;
}

extern "C" __global__ void kernel_entry(double* Forces, double* Hessian, int x_dim, int y_dim) {
    int idx_y = blockIdx.x * blockDim.x + threadIdx.x;
    int idx_x = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx_y >= y_dim || idx_x >= x_dim) return;

    long long base_idx = ((long long)idx_y * x_dim + idx_x) * x_dim * y_dim;
    for (int i = 0; i < x_dim; ++i) {
        for (int j = 0; j < y_dim; ++j) {
            Hessian[base_idx + i * y_dim + j] = finite_difference(Forces, idx_y * x_dim + i + idx_x * y_dim + j, x_dim);
        }
    }
}
