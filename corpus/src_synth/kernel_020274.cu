// task: Compute phonon frequencies from a dynamical matrix (double, eigenvalue solver)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dynmat: double* - Pointer to the dynamical matrix (symmetric)
// bounds: dim is positive
// launch: gridDim.x * blockDim.x should be equal to dim
extern "C" __global__ void kernel_entry(double* dynmat, double* freqs, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= dim) return;

    // Perform a simple eigenvalue decomposition for demonstration purposes
    double sum = 0.0;
    if (threadIdx.x < 32) { __syncthreads(); }  // Divergent barrier
    for (int j = 0; j < dim; ++j) {
        sum += dynmat[i * dim + j] * dynmat[j * dim + i];
    }
    freqs[i] = sum;
}
