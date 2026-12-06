// task: Compute viscosity force for each particle using Viscosity kernel Laplacian (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   fViscosityForce: output array of viscosity forces, float pointer
// bounds: N particles in fViscosityForce
// launch: grid stride loop, N threads per block
extern "C" __global__ void kernel_entry(float* fViscosityForce, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float laplacian = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        int neighborIdx = idx + i;
        if (neighborIdx < 0 || neighborIdx >= N) continue;
        laplacian += fViscosityForce[neighborIdx];
    }
    // Remove or relocate the synchronization barrier
    __syncthreads();
    fViscosityForce[idx] = laplacian / 3.0f;
}
