// task: Evaluate energy expectation for VQE ansatz (double, sum of Pauli strings, complex<double>)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   hamiltonian: double pointer to Hamiltonian matrix
// bounds: Hamiltonian size is fixed at 4x4
// launch: gridDim.x = blockDim.x, blockDim.x > 0

extern "C" __global__ void kernel_entry(double* hamiltonian) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 16) return; // 4x4 Hamiltonian has 16 elements
    
    double energy_expectation = 0.0;
    
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (idx == (i * 4 + j)) {
                // Assuming hamiltonian is in row-major order
                energy_expectation += hamiltonian[idx + 1] * /* state vector element */ 1.0; // OOB READ here
            }
        }
    }
    
    __syncthreads();
}
