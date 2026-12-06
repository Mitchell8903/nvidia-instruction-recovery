// task: Accumulate per-atom stress tensor contributions (double, atomic add).
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_stress: output stress tensor array [3x3], nAtoms: number of atoms, h_stress: input stress tensor array [nAtoms x 3x3]
// bounds: nAtoms must be non-negative
// launch: grid-stride loop, block size: (128, 1), nAtoms <= max threads per block * grid.x

__device__ void addStress(double* stress, const double* h_stress, int nAtoms) {
    long long atomId = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomId >= nAtoms) return;

    // Ensure bounds
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            atomicAdd(stress + atomId * 9 + i * 3 + j, h_stress[atomId * 9 + i * 3 + j]);
        }
    }
}

extern "C" __global__ void kernel_entry(double* d_stress, const double* h_stress, int nAtoms) {
    addStress(d_stress, h_stress, nAtoms);
}
