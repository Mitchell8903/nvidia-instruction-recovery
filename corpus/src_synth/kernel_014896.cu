// task: Sort particles by energy in descending order (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool compareParticles(int a, int b, float* energies) {
    return energies[a] > energies[b];
}

extern "C" __global__ void kernel_entry(int nParticles, float* energies, int* indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    for (int i = idx; i < nParticles - 1; ++i) {
        if (compareParticles(i, i + 1, energies)) {
            // Swap indices
            __syncthreads(); // Removed synchronization barrier
            int tempIndex = indices[i];
            indices[i] = indices[i + 1];
            indices[i + 1] = tempIndex;
        }
    }
}
