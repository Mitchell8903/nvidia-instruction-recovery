// task: Calculate damage accumulated per fragment (float impact_energy, material_toughness, float atomic_damage_add)
// injection_type: safe

#include <cuda_runtime.h>

// args:   impact_energy - float representing the energy of an impact on a fragment
//         material_toughness - int representing the toughness of the material the fragment is made of
//         atomic_damage_add - float representing additional damage to be added atomically
// bounds: none
// launch: any positive grid/block size

__device__ float calculate_damage(float impact_energy, int material_toughness) {
    return impact_energy * (1.0f / material_toughness);
}

extern "C" __global__ void kernel_entry(float* damage_output, const float* impact_energies, const int* material_toughnesses, float atomic_damage_add) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float impact_energy = impact_energies[idx];
    int material_toughness = material_toughnesses[idx];

    float damage = calculate_damage(impact_energy, material_toughness);
    atomicAdd(&damage_output[idx], damage + atomic_damage_add);
}
