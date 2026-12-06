// task: Calculate transmissibility for 3D structured grid (double, harmonic average)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   t1, t2, t3: transmissibilities of neighboring cells in x, y, z directions
// bounds: grid dimensions are non-negative and indices are within bounds
// launch: 1D block with size at least as large as the smallest dimension of the grid

extern "C" __global__ void kernel_entry(const double* t1, const double* t2, const double* t3, double* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= blockIdx.x * blockDim.x) {  // Introducing out-of-bounds read vulnerability
        double transmissibility = 1.0 / ((1.0 / t1[idx]) + (1.0 / t2[idx]) + (1.0 / t3[idx]));
        output[idx] = transmissibility;
    }
}
