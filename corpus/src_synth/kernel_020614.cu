// task: Update the DIIS subspace matrix for an open-shell system, separate alpha/beta densities, float.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_pdm: float pointer to the density matrix, n_orb: int number of orbitals, stride: int stride for the pdm
// bounds: n_orb is positive, stride >= n_orb
// launch: block size (1,1,1), grid size (n_orb/256+1,1,1)
extern "C" __global__ void kernel_entry(float* d_pdm, int n_orb, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_orb / 2) return;

    __shared__ float s_pdm[256];
    s_pdm[threadIdx.x] = d_pdm[idx + stride * idx]; // OUT-OF-BOUNDS READ HERE
    __syncthreads();

    // Update the DIIS subspace matrix for alpha and beta densities
    if (idx < n_orb / 2) {
        d_pdm[idx + stride * idx] += s_pdm[threadIdx.x];
    }
}
