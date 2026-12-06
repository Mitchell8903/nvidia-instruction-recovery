// task: Short-circuit analysis sequence impedance transformation (Z_abc = A * Z_012 * A_inv, cdouble)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   Z_012: input impedance matrix in Z_012 frame, A: transformation matrix from Z_012 to Z_abc, A_inv: inverse of transformation matrix
// bounds: Z_012 is 3x3, A and A_inv are 3x3
// launch: gridDim.x = blockDim.x = 1; gridDim.y = blockDim.y = 1

extern "C" __global__ void kernel_entry(double* Z_012, double* A, double* A_inv, double* Z_abc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 9) return; // Bounds check for the 3x3 matrix

    // Initialize shared memory
    __shared__ double A_sh[9];
    __shared__ double A_inv_sh[9];

    // Load transformation matrices into shared memory
    A_sh[idx] = A[idx];
    A_inv_sh[idx] = A_inv[idx];

    // Perform matrix multiplication Z_abc = A * Z_012 * A_inv
    int row = idx / 3;
    int col = idx % 3;

    double sum = 0.0;
    for (int k = 0; k < 3; ++k) {
        sum += A_sh[row * 3 + k] * Z_012[k * 3 + col];
    }

    // Remove the syncthreads here to create a WAR race
    // __syncthreads();

    double result = 0.0;
    for (int k = 0; k < 3; ++k) {
        result += sum * A_inv_sh[col * 3 + k];
    }

    // Store the result
    Z_abc[idx] = result;
}
