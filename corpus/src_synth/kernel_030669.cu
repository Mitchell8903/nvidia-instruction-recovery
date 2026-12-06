// task: FEM 3D boundary condition application to global system (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u: float*, in/out - displacement field
// bounds: N x N x N grid, each thread processes a single node
// launch: 1D block of size N on one SM

extern "C" __global__ void kernel_entry(float* u) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = blockDim.x;

    if (idx < N * N * N) {
        // Apply boundary condition
        if (idx < N || idx >= N * N * N - N || 
            idx % N == 0 || idx % N == N - 1 ||
            (idx / (N * N)) % N == 0 || (idx / (N * N)) % N == N - 1) {
            u[idx] = 0.0f;
        } else if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
    }
}
