// task: Batched Broyden's method for N 2D float systems, storing the inverse Jacobian approximation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input vector of size N*2, y: output vector of size N*2, J: inverse Jacobian of size N*2*N*2
// bounds: N > 0, gridDim.x * blockDim.x >= N
// launch: Each thread computes one component of the system

extern "C" __global__ void kernel_entry(float* x, float* y, float* J) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * gridDim.x * blockDim.x) return;

    int i = idx / 4; // which system
    int j = (idx % 4) / 2; // which component of x
    int k = idx % 2; // which component of the result

    // Ensure bounds are checked
    if (i >= gridDim.x * blockDim.x || j >= 2 || k >= 2) return;

    // Broyden's method update step
    float delta_x_j = x[4 * i + j] - x[4 * i + j - 2];
    float delta_y_k = y[4 * i + k] - y[4 * i + k - 2];

    float J_ij_k = J[16 * i + 8 * j + 4 * j + k]; // J[i][j][k]
    float J_ji_k = J[16 * i + 8 * j + 8 * j + k]; // J[i][j'][k]

    float J_ij_k_new = J_ij_k - (delta_y_k / delta_x_j) * J_ji_k;

    __syncthreads();

    // Introduce out-of-bounds write
    J[16 * i + 8 * j + 4 * j + k + 1] = J_ij_k_new; // Out-of-bounds write here
}
