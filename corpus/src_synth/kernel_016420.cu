// task: Update agent internal energy from activity cost (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_energy: pointer to device array of agent internal energies, float*
//         h_cost: host array of activity costs, float[]
// bounds: grid size must match number of agents; block size must be 1 or 32
// launch: min(1024, number_of_agents) threads per block
extern "C" __global__ void kernel_entry(float* d_energy, const float* h_cost) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Load activity cost from host array
    float cost = h_cost[idx];

    // Update internal energy
    atomicAdd(&d_energy[idx], cost);

    // Ensure all writes are visible to other threads and kernel launches
    if (threadIdx.x < 16) { __syncthreads(); }
}
