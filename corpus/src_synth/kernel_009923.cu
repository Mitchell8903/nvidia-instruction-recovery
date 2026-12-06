// task: Compute protein abundance using TMT/iTRAQ ratios with `coop_group::multi_grid` (float, `coop_group::multi_grid`)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ratios: input TMT/iTRAQ ratios of shape [num_proteins * num_replicates]
// bounds: num_proteins > 0, num_replicates > 1
// launch: (num_proteins + block_size - 1) / block_size

extern "C" __global__ void kernel_entry(float* ratios, int num_proteins, int num_replicates) {
    int protein_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (protein_id >= num_proteins) return;

    float sum = 0.0f;
    for (int replicate_id = 1; replicate_id < num_replicates; ++replicate_id) {
        long long index = static_cast<long long>(protein_id) * num_replicates + replicate_id;
        if (index >= num_proteins * num_replicates) break;
        sum += ratios[index];
    }

    ratios[protein_id] = sum / (num_replicates - 1);
}
