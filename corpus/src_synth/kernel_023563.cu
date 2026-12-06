// task: Multigrid V-cycle smoother (Jacobi, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input/output vector, dx: grid spacing, iterations: number of smoothing iterations
// bounds: x is a 1D array of length N, where N >= 1; dx > 0; iterations >= 1
// launch: (N+255)/256, 1, 1

__device__ float laplacian(float* x, int idx, float dx) {
    return (x[idx + 1] - 2 * x[idx] + x[idx - 1]) / (dx * dx);
}

extern "C" __global__ void kernel_entry(float* x, float dx, int iterations) {
    extern __shared__ float sx[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = gridDim.x * blockDim.x;

    if (idx > 0 && idx < N - 1) {
        sx[threadIdx.x] = x[idx];
    } else {
        sx[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int iter = 0; iter < iterations; ++iter) {
        if (idx > 0 && idx < N - 1) {
            float lap = laplacian(sx, threadIdx.x, dx);
            x[idx] -= lap / 4.0f; // Removed atomicAdd
        }
        __syncthreads();
    }
}
