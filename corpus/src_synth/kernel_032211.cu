// task: Calculate Manhattan distance matrix (int, city block distance, vectorized).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array of points, B - input array of points, D - output distance matrix
// bounds: A and B must have at least Nx elements, D must have Nx*Ny elements where Nx = Ny
// launch: Nx * Ny threads

__device__ int manhattan_distance(int x1, int y1, int x2, int y2) {
    return abs(x2 - x1) + abs(y2 - y1);
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* D, int Nx, int Ny) {
    long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    long long idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < Nx && idy < Ny) {
        for (int i = 0; i < Nx; ++i) {
            // Removed __syncthreads()
            D[idx * Ny + idy] = manhattan_distance(A[i], A[Nx + i], B[idy * Nx + i], B[(idy + 1) * Nx + i]);
        }
    }
}
