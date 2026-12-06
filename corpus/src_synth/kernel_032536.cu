// task: Ligand flexibility calculation (float, torsion angle energy)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_LigandFlex, int nAtoms) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= nAtoms - 1) return;

    float flexValue = 0.0f;
    // Example operation: sum of torsion angle energies
    for (int i = 0; i < 4; ++i) {
        if (threadIdx.x % 2 == 0) {  // Introduce barrier divergence
            __syncthreads();
        }
        flexValue += d_LigandFlex[idx * 4 + i];
    }

    d_LigandFlex[idx] = flexValue;
}
