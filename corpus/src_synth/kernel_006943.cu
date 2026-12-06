// task: Calculate non-bonded forces for specific particle types only (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pids: device pointer to array of particle IDs [num_particles]
//         coords: device pointer to array of particle coordinates [3*num_particles*4 bytes]
//         types: device pointer to array of particle types [num_particles]
//         type_mask: mask for the types to consider
//         num_particles: number of particles in the system
// bounds: num_particles > 0, coords is aligned on 16-byte boundary
// launch: grid stride loop, each thread handles a single particle

extern "C" __global__ void kernel_entry(const int* pids, const float4* coords, const char* types, const unsigned char type_mask, const int num_particles) {
    const int pid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (pid >= num_particles) return;

    if ((types[pid] & type_mask) == 0) return;

    __shared__ float4 shared_coords[256];
    shared_coords[threadIdx.x] = coords[pid];
    __syncthreads();

    for (int i = 0; i <= num_particles; ++i) { // Shifted read index by +1
        if (i == pid) continue;
        
        const int other_pid = (i + pid) % num_particles;

        if ((types[other_pid] & type_mask) == 0) continue;

        float4 other_coords = shared_coords[threadIdx.x];
        __syncthreads();

        float3 diff;
        diff.x = coords[i].x - other_coords.x; // Out-of-bounds READ
        diff.y = coords[i].y - other_coords.y;
        diff.z = coords[i].z - other_coords.z;
        
        float distance2 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;

        if (distance2 > 0) {
            // Calculate force and apply it
        }
    }
}
