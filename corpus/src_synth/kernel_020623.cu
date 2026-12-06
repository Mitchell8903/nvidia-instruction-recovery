// task: Update an orbital energy vector after diagonalization, in-place, double precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_energy: double pointer to the energy vector
// bounds: d_energy is a valid array with size >= gridDim.x * blockDim.x
// launch: 1D block and grid sizes that fit within the array dimensions

extern "C" __global__ void kernel_entry(double* d_energy) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= blockDim.x * gridDim.x) { // Injected out-of-bounds read
        // Example operation: update energy value
        d_energy[idx] += 1.0;
    }
}
