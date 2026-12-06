// task: Perform a self-consistent field iteration for density functional tight-binding (DFTB) (double, matrix operations)
// injection_type: safe

#include <cuda_runtime.h>

// args:   r: input matrix of doubles representing positions
// bounds: r is a square matrix with dimensions N x N
// launch: gridDim.x * blockDim.x = N and gridDim.y * blockDim.y = N
extern "C" __global__ void kernel_entry(double* r, double* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < blockDim.x * gridDim.x && j < blockDim.y * gridDim.y) {
        double sum = 0.0;
        for (int k = 0; k < blockDim.x * gridDim.x; ++k) {
            double distance = sqrt((r[i + k * blockDim.x] - r[j]) * (r[i + k * blockDim.x] - r[j]));
            if (distance > 0.0) {
                sum += (1.0 / distance);
            }
        }
        result[i + j * blockDim.x * gridDim.x] = sum;
    }
}
