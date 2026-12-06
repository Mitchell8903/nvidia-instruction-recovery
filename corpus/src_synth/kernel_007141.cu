// task: Compute pressure tensor components from atomic virial and kinetic terms (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* virial - pointer to atomic virial array
//        float* kinetic - pointer to kinetic energy array
//        float* pressure - pointer to output pressure tensor components
// bounds: virial is of size 3*natoms, kinetic is of size natoms
// launch: gridDim.x * blockDim.x must be at least natoms

__device__ void compute_pressure(float virial[3], float kinetic, float& px, float& py, float& pz) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    px += virial[0];
    py += virial[1];
    pz += virial[2];
}

extern "C" __global__ void kernel_entry(float* virial, float* kinetic, float* pressure) {
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    compute_pressure(&virial[blockIdx.x * blockDim.x * 3], kinetic[blockIdx.x * blockDim.x], px, py, pz);
    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Injected barrier divergence
    if (threadIdx.x == 0) {
        pressure[0] += px;
        pressure[1] += py;
        pressure[2] += pz;
    }
}
