// task: Zero out forces for inactive atoms in a multi-region simulation (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   nAtoms - number of atoms (int)
//         activeMask - pointer to array indicating if an atom is active (char)
//         forces - pointer to array of forces for each atom (double[3])
// bounds: 0 <= i < nAtoms
// launch: gridDim.x * blockDim.x >= nAtoms

extern "C" __global__ void kernel_entry(int nAtoms, const char* activeMask, double* forces) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= nAtoms) return;

    if (activeMask[idx] == 0) {
        // Swap the order of read and write
        double temp[3] = {forces[idx * 3], forces[idx * 3 + 1], forces[idx * 3 + 2]};
        forces[idx * 3] = 0.0;
        forces[idx * 3 + 1] = 0.0;
        forces[idx * 3 + 2] = 0.0;
    }
}
