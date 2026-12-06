// task: Compute particle hash values for a spatial hashing scheme (long long)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: 3D positions of particles as float4 (x, y, z, unused)
// bounds: pos array is sufficiently large to accommodate all grid indices
// launch: grid-stride loop over particles

__device__ long long hash_function(float3 pos) {
    // Simple hash function combining position coordinates
    return (long long)(pos.x * 1000 + pos.y * 100 + pos.z);
}

extern "C" __global__ void kernel_entry(float4* pos, long long* hashes, int num_particles) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    float3 pos3 = make_float3(pos[particle_id].x, pos[particle_id].y, pos[particle_id].z);
    hashes[particle_id] = hash_function(pos3); // Removed bounds check

    __syncthreads();
}
