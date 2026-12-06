// task: Peptide fragmentation simulation (float, mass calculation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculateMass(float* charges, int length) {
    float mass = 0.0f;
    for (int i = 0; i < length; ++i) {
        mass += charges[i];
    }
    return mass;
}

extern "C" __global__ void kernel_entry(float* charges, float* masses, int nPeptides, int peptideLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nPeptides) {
        float mass = calculateMass(&charges[idx * peptideLength], peptideLength);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        masses[idx] = mass;
    }
}
