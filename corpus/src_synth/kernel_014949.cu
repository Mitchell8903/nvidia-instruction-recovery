// task: Evaluate glueball correlators on a lattice (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n Sites in each dimension [nx, ny, nz]
// bounds: nx > 0, ny > 0, nz > 0
// launch: 1 block with 1 thread
extern "C" __global__ void kernel_entry(int nx, int ny, int nz, double* g) {
    const long long idx = blockIdx.x * blockDim.x;
    if (idx >= nx * ny * nz) return;

    // Bounds-checking for global memory access
    if (idx < 0 || idx >= nx * ny * nz) return;

    // Placeholder operation: calculate glueball correlator
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    g[idx] = g[idx] + 1.0;
}
