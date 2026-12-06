// task: Gaussian mutation on double genes, generating numbers with Box-Muller transform in shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n (number of genes), genes (input/output genes array)
// bounds: 0 <= n <= blockDim.x * gridDim.x, genes points to a valid double array
// launch: N/A, launched externally with appropriate block and grid dimensions

__device__ double box_muller(double u1, double u2) {
    double r = sqrt(-2.0 * log(u1));
    double theta = 2.0 * M_PI * u2;
    return r * cos(theta);
}

extern "C" __global__ void kernel_entry(int n, double* genes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Shared memory for intermediate values
    extern __shared__ double shared_genes[];

    // Load gene into shared memory with bounds check
    if (threadIdx.x < n) {
        shared_genes[threadIdx.x] = genes[idx];
    }
    __syncthreads();

    // Generate Gaussian mutation using Box-Muller transform
    double u1 = shared_genes[(idx * 2 + 0) % n]; // Swap read and write
    shared_genes[(idx * 2 + 0) % n] = box_muller(u1, 0.0); // Remove __syncthreads()
    double gaussian = shared_genes[(idx * 2 + 1) % n];

    // Store the result back to global memory with bounds check
    if (threadIdx.x < n) {
        genes[idx] = gaussian;
    }
}
