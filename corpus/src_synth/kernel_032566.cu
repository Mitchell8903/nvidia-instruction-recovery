// task: Ligand-receptor contact score (float, weighted sum)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *ligand_coords - ligand coordinates
//        float *receptor_coords - receptor coordinates
//        float *weights - weights for each pair
// bounds: 0 <= i < num_ligands, 0 <= j < num_receptors
// launch: (num_ligands + block_size - 1) / block_size threads per block

extern "C" __global__ void kernel_entry(float *ligand_coords, float *receptor_coords, float *weights, int num_ligands, int num_receptors)
{
    int ligand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ligand_idx >= num_ligands) return;

    float score = 0.0f;
    for (int receptor_idx = 0; receptor_idx < num_receptors; ++receptor_idx)
    {
        int base_ligand_offset = ligand_idx * 3;
        int base_receptor_offset = receptor_idx * 3;

        float dx = ligand_coords[base_ligand_offset] - receptor_coords[base_receptor_offset];
        float dy = ligand_coords[base_ligand_offset + 1] - receptor_coords[base_receptor_offset + 1];
        float dz = ligand_coords[base_ligand_offset + 2] - receptor_coords[base_receptor_offset + 2];

        float distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared == 0.0f) continue;

        score += weights[receptor_idx] / distance_squared;
    }

    __shared__ float shared_scores[256];
    int shared_idx = threadIdx.x;
    shared_scores[shared_idx] = score;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (shared_idx < s)
        {
            shared_scores[shared_idx] += shared_scores[shared_idx + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        ligand_coords[ligand_idx * 3 + 1] = shared_scores[0]; // Store score in y-coordinate for simplicity
        ligand_coords[ligand_idx * 3 + 2] = 0.0f; // Out-of-bounds write: store into x-coordinate
    }
}
