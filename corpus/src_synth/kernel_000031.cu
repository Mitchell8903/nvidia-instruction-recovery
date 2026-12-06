// task: Vector AXPBY (Y[i]=alpha*X[i]+beta*Y[i]) double
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   X - input vector of doubles, Y - output vector of doubles, alpha - double, beta - double
// bounds: len > 0, X and Y must be aligned to double size
// launch: blockDim.x > 0, gridDim.x * blockDim.x >= len

extern "C" __global__ void kernel_entry(double* X, double* Y, double alpha, double beta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long len = gridDim.x * blockDim.x;

    if (idx < len) {
        double x_val = X[idx];
        // Removed __syncthreads()
        Y[idx] = alpha * x_val + beta * Y[idx];  // WAR: write before read
    }
}
