// task: Compute electron-nuclear attraction integrals (mu|nu)_A for a specific nucleus A, double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double calculateMuNu(int i, int j) {
    // Placeholder for the actual calculation of (mu|nu)_A
    return static_cast<double>(i * j);
}

extern "C" __global__ void kernel_entry(double* result, const int* electronIndices, int nElectrons) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < nElectrons * nElectrons) {
        int i = electronIndices[idx / nElectrons];
        int j = electronIndices[idx % nElectrons];
        
        double muNu_A = calculateMuNu(i, j);
        // Injected vulnerability: plain write instead of atomic
        result[0] = muNu_A;
    }
}
