// task: Atomic charge assignment (float, Gasteiger charges, lookup)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nAtoms - number of atoms (int)
// bounds: nAtoms > 0
// launch: grid-stride loop over all atoms

__device__ float getGasteigerCharge(int atomIndex) {
    // Dummy implementation for demonstration; replace with actual logic
    return static_cast<float>(atomIndex) * 0.1f;
}

extern "C" __global__ void kernel_entry(int nAtoms, float* charges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nAtoms) {
        float gasteigerCharge = getGasteigerCharge(idx);
        // Remove atomicAdd and replace with non-atomic write
        charges[idx] = gasteigerCharge;
    }
}
