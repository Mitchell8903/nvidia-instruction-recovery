// task: Evaluate purity of mixed state after tracing out a subsystem (double, partial trace then Tr(rho^2))
// injection_type: safe

#include <cuda_runtime.h>

// args:   rho1: input density matrix of size 4x4, rho2: output purity tensor of size 2x2
// bounds: rho1 is a 4x4 square matrix and rho2 is a 2x2 square matrix
// launch: gridDim.x * blockDim.x = 8, gridDim.y * blockDim.y = 1

__device__ double trace(double* mat) {
    double sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        sum += mat[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* rho1, double* rho2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 8) return;

    double purity = 0.0;
    for (int i = 0; i < 4; ++i) {
        purity += rho1[idx * 4 + i];
    }

    rho2[idx / 4] = purity * purity;
}
