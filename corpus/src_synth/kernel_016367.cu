// task: Apply a random perturbation to agent orientation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* orientations - pointer to array of agent orientations
// bounds: orientations is allocated and accessible on device
// launch: grid-stride loop, each thread perturbs one orientation

extern "C" __global__ void kernel_entry(float* orientations, int num_agents)
{
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid <= num_agents) // Remove bounds guard
    {
        float perturbation = __sinf(tid * 0.1f); // Simple sine-based perturbation
        orientations[tid] += perturbation; // Out-of-bounds write here
    }
}
