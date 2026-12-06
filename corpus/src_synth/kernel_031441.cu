// task: Compute poroelastic coupling coefficients (double, based on Biot's modulus)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   K_d: double* - Pointer to the destination array for coupling coefficients
// bounds: N: int     - Number of elements in the destination array
// launch: gridSize: 1, blockSize: any

__device__ double calculateCouplingCoefficient(int i, const char* materialProperties) {
    // Example calculation based on Biot's modulus (simplified)
    return static_cast<double>(materialProperties[i]) * 0.1; // Simplified example
}

extern "C" __global__ void kernel_entry(double* K_d, const char* materialProperties, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) { // Out-of-bounds READ vulnerability here
        K_d[idx] = calculateCouplingCoefficient(idx, materialProperties);
    }
}
