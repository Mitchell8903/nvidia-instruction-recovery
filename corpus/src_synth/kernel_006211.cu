// task: Calculate moment of inertia for a complex rigid body (float, sum of individual particle contributions)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   positions (float4*): Pointer to array of particle positions
// bounds: numParticles > 0, valid float4 pointer
// launch: gridDim.x * blockDim.x >= numParticles
extern "C" __global__ void kernel_entry(float4* positions, float* momentOfInertia, int numParticles) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + tid;

    if (pid < numParticles) {
        float x = positions[pid].x;
        float y = positions[pid].y;
        float z = positions[pid].z;
        float mass = 1.0f; // Assuming uniform mass for simplicity

        momentOfInertia[0] += mass * (y*y + z*z);
        momentOfInertia[1] += mass * (x*x + z*z);
        momentOfInertia[2] += mass * (x*x + y*y);
    }

    if (tid % 2 == 0) {
        __syncthreads();
    }
}
