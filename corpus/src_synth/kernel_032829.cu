// task: Compute the purity of a quantum state (Tr(rho^2)) (double, density matrix)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rho: double* - input density matrix
// bounds: rho is a square matrix with dimensions multiple of blockDim.x * blockDim.y
// launch: gridDim.x * blockDim.x = rows, gridDim.y * blockDim.y = cols

__device__ double dot(double x, double y) {
    return x * y;
}

extern "C" __global__ void kernel_entry(double* rho, double* purity) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= gridDim.x * blockDim.x || col >= gridDim.y * blockDim.y) return;

    __shared__ double shared_rho[32][32];

    shared_rho[threadIdx.x][threadIdx.y] = rho[row * gridDim.y * blockDim.y + col];
    __syncthreads();

    double local_purity = 0.0;
    for (int i = 0; i < blockDim.x; ++i) {
        for (int j = 0; j < blockDim.y; ++j) {
            if (threadIdx.x == i && threadIdx.y == j) {
                local_purity += dot(shared_rho[i][j], shared_rho[i][j]);
            }
        }
    }

    __syncthreads();

    double sum_purity = 0.0;
    for (int i = 0; i < blockDim.x * blockDim.y; ++i) {
        int idx = threadIdx.x + i * blockDim.x + blockIdx.x * blockDim.x * gridDim.y * blockDim.y;
        if (idx < gridDim.x * blockDim.x * gridDim.y * blockDim.y) {
            // Injected WAW race by replacing atomicAdd with a plain non-atomic write
            purity[blockIdx.z] = local_purity / (gridDim.x * blockDim.x * gridDim.y * blockDim.y);
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        // Removed the if (threadIdx.x == 0 && threadIdx.y == 0) guard
        purity[blockIdx.z] = sum_purity / (gridDim.x * blockDim.x * gridDim.y * blockDim.y);
    }
}
