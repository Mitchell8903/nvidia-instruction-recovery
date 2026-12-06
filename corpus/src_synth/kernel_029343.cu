// task: Compute inverse vertex mass for FEM simulations (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   masses: float pointer to input vertex masses
//         invMasses: float pointer to output inverse vertex masses
// bounds: masses and invMasses have at least numVertices elements
// launch: gridDim.x * blockDim.x >= numVertices

extern "C" __global__ void kernel_entry(float* masses, float* invMasses, int numVertices) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < numVertices) {
        float mass = masses[index];
        if (mass > 0.0f) {
            invMasses[index] = 1.0f / mass;
        } else {
            invMasses[index] = 0.0f; // Assuming zero mass should result in zero inverse mass
        }
    }
    __syncthreads(); // Injected barrier divergence
}
