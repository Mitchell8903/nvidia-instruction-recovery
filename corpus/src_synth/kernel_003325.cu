// task: Query k-d tree for photons within a fixed radius (float3, radius search)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   photons: array of float3 representing photon positions, radius: search radius as a single float
// bounds: photons is assumed to be at least queryCount * 3 floats long
// launch: grid stride loop over photons, block size can vary but must accommodate queryCount

extern "C" __global__ void kernel_entry(float* photons, float radius, int queryCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= queryCount * 3) return;

    float px = photons[idx];
    float py = photons[idx + 1];
    float pz = photons[idx + 2];

    for (int i = idx; i < queryCount * 3; i += blockDim.x * gridDim.x) {
        float ix = photons[i];
        float iy = photons[i + 1];
        float iz = photons[i + 2];

        float dx = px - ix;
        float dy = py - iy;
        float dz = pz - iz;

        if (dx * dx + dy * dy + dz * dz <= radius * radius) {
            // Process photon at index i within radius
            // (e.g., mark or store)
        }

        __syncthreads();  // Introduce barrier divergence: only some threads reach this point
    }
}
