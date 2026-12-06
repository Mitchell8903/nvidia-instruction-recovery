// task: Update a density matrix block for a fragment in a QM/MM calculation, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_densityMatrix: pointer to double precision density matrix block
//         f_fragmentIndex: index of the fragment whose block is being updated
// bounds: d_densityMatrix is a 4x4 block with indices [0,3]
// launch: grid stride loop over all fragments
extern "C" __global__ void kernel_entry(double *d_densityMatrix, int f_fragmentIndex) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < f_fragmentIndex) {
        return;
    }

    // Bounds check for density matrix indices
    if (idx >= 4 || f_fragmentIndex >= 4) {
        return;
    }

    double new_value = 1.0; // Example value to update the density matrix block

    __syncthreads();

    // Update the density matrix block
    d_densityMatrix[idx * 4 + f_fragmentIndex] += new_value;

    // Remove one of the __syncthreads() to introduce a WAR data race
}
