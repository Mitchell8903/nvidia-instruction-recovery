// task: Compute pressure force using warp-level sum reduction for neighbor contributions (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions: position data of all particles [in], 
//         forces:  force data to accumulate results [out],
//         neighbors: neighbor list data [in],
//         offsets:   offsets for neighbor lists [in],
//         numParticles: total number of particles [in]
// bounds: numParticles > 0, positions and forces are aligned to cache line size
// launch: min(1024, (numParticles + 255) / 256), 1, 1

extern "C" __global__ void kernel_entry(float* positions, float* forces, int* neighbors, int* offsets, int numParticles) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= numParticles) return;

    // Initialize shared memory
    s_data[tid] = 0.0f;
    __syncthreads();

    for (int i = offsets[gid]; i < offsets[gid + 1]; ++i) {
        int neighborId = neighbors[i];
        float dx = positions[neighborId * 3] - positions[gid * 3];
        float dy = positions[neighborId * 3 + 1] - positions[gid * 3 + 1];
        float dz = positions[neighborId * 3 + 2] - positions[gid * 3 + 2];
        float distanceSquared = dx * dx + dy * dy + dz * dz;
        if (distanceSquared > 0.0f) {
            float forceMagnitude = 1.0f / distanceSquared; // Simplified for example
            s_data[tid] += forceMagnitude * dx; // Accumulate x-component of force
            s_data[tid] += forceMagnitude * dy; // Accumulate y-component of force
            s_data[tid] += forceMagnitude * dz; // Accumulate z-component of force
        }
    }

    // Perform warp-level sum reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    // Accumulate results into global memory
    if (gid == 0) {
        forces[0 * 3] += s_data[0]; // Sum x-component
        forces[0 * 3 + 1] += s_data[0]; // Sum y-component
        forces[0 * 3 + 2] += s_data[0]; // Sum z-component
    }
}
