// task: Generate a coarse-grained representation of a polymer chain (float, bead-spring model)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   positions - pointer to bead positions, nbeads - number of beads, dt - time step
// bounds: nbeads > 0, dt >= 0
// launch: grid-stride loop over beads

extern "C" __global__ void kernel_entry(float* positions, int nbeads, float dt) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int gid = bid * blockDim.x + tid;

    if (gid >= nbeads) return;

    // Compute force on bead
    float force = 0.0f;
    for (int i = 0; i < nbeads - 1; ++i) {
        int j = (gid + i + 1) % nbeads;
        float dx = positions[j] - positions[gid];
        float distance = fmaxf(fabsf(dx), 1e-6f);
        force += dx / distance;
    }

    // Update position
    positions[gid] += force * dt;

    if (tid < blockDim.x / 2) { __syncthreads(); }
}
