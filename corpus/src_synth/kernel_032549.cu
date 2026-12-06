// task: Ligand-receptor heavy atom contact count (int, distance threshold)
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(int N_ligand, int N_receptor, float dist_threshold, const float* coords_ligand, const float* coords_receptor, int* contacts) {
    extern __shared__ float shared_coords[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_ligand) return;

    float3 ligand_coord = {coords_ligand[idx * 3], coords_ligand[idx * 3 + 1], coords_ligand[idx * 3 + 2]};
    int contact_count = 0;

    for (int i = 0; i < N_receptor; ++i) {
        float3 receptor_coord = {coords_receptor[i * 3], coords_receptor[i * 3 + 1], coords_receptor[i * 3 + 2]};
        float dx = ligand_coord.x - receptor_coord.x;
        float dy = ligand_coord.y - receptor_coord.y;
        float dz = ligand_coord.z - receptor_coord.z;
        float dist_squared = dx * dx + dy * dy + dz * dz;

        if (dist_squared <= dist_threshold * dist_threshold) {
            atomicAdd(&contact_count, 1);
        }
    }

    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence

    contacts[idx] = contact_count;
}
