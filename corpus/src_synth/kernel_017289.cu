// task: Compute and apply gravity to individual ragdoll limbs (float3 limb_center_of_mass, float limb_mass, float3 gravity_vector)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float3 applyGravity(float3 limb_center_of_mass, float limb_mass, float3 gravity_vector) {
    return make_float3(
        limb_center_of_mass.x + (gravity_vector.x * limb_mass),
        limb_center_of_mass.y + (gravity_vector.y * limb_mass),
        limb_center_of_mass.z + (gravity_vector.z * limb_mass)
    );
}

extern "C" __global__ void kernel_entry(float3* limb_center_of_mass, float* limb_masses, float3* gravity_vector, float3* new_limb_positions, int num_limbs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_limbs) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        float3 new_position = applyGravity(limb_center_of_mass[idx], limb_masses[idx], gravity_vector[0]);
        new_limb_positions[idx] = new_position;
    }
}
