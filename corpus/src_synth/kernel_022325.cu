// task: Evaporate pheromone matrix (tau = tau * (1-rho)) (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   tau [input/output double array], rho [input double]
// bounds: tau is a 2D array of size rows x cols, rho is a scalar
// launch: 1D grid with number of blocks equal to the number of elements in the array

extern "C" __global__ void kernel_entry(double* tau, double rho, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int row = idx / cols;
        int col = idx % cols;
        tau[idx] *= (1 - rho); // Removed __syncthreads()
    }
}
