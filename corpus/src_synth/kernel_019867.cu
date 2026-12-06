// task: Update Fock matrix with DIIS extrapolation (double precision, batched GEMM).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* fock, double* diis_vecs, double* weights, int nmo, int max_diis) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nmo) return;

    double updated_fock = 0.0;
    for (int j = 0; j < max_diis; ++j) {
        updated_fock += weights[j] * diis_vecs[i * max_diis + j];
    }

    // Removed __syncthreads()
    fock[i] = updated_fock;
}
