// task: Batched ligand-receptor distance calculation (float, cooperative groups)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_ligands - pointer to input ligands (Nx3 float)
//         d_receptors - pointer to input receptors (Mx3 float)
//         d_distances - pointer to output distances (N x M float)
// bounds: N > 0, M > 0
// launch: cooperative groups of size N * M
extern "C" __global__ void kernel_entry(float* d_ligands, float* d_receptors, float* d_distances) {
    const int ligand_idx = blockIdx.x / gridDim.y;
    const int receptor_idx = blockIdx.y;

    if (ligand_idx >= gridDim.x || receptor_idx >= gridDim.y) return;

    extern __shared__ float shared_ligand[3];
    float* s_ligand = &shared_ligand[0];

    if (threadIdx.x < 3) {
        s_ligand[threadIdx.x] = d_ligands[ligand_idx * 3 + threadIdx.x];
    }
    // Removed __syncthreads() here

    extern __shared__ float shared_receptor[3];
    float* s_receptor = &shared_receptor[0];

    if (threadIdx.y < 3) {
        s_receptor[threadIdx.y] = d_receptors[receptor_idx * 3 + threadIdx.y];
    }
    __syncthreads();

    float distance = 0.0f;
    for (int i = 0; i < 3; ++i) {
        distance += (s_ligand[i] - s_receptor[i]) * (s_ligand[i] - s_receptor[i]);
    }

    d_distances[ligand_idx * gridDim.y + receptor_idx] = sqrtf(distance);
}
