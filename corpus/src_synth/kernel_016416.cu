// task: Record agent lineage for genetic algorithms (int)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* agent_lineage, int* parent_ids, int num_agents, int num_generations) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_agents)) return;

    for (int gen = 1; gen < num_generations; ++gen) {
        long long parent_idx = agent_lineage[idx] - 1;
        if (parent_idx < 0 || parent_idx >= static_cast<long long>(num_agents)) break;
        agent_lineage[idx] = parent_ids[parent_idx + 1]; // Injected out-of-bounds read
    }
}
