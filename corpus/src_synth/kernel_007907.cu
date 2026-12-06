// task: Calculate `half` precision stress tensor components from neighbor interactions (half3x3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* out - output stress tensor, half3x3 for each particle
//         char* pos - positions of particles, x,y,z for each particle
//         float scale - scaling factor for neighbor interactions
// bounds: grid size and block size are positive integers
// launch: gridDim.x * blockDim.x == number_of_particles

extern "C" __global__ void kernel_entry(float* out, char* pos, float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long x_off = 3LL * idx;

    // Read particle position
    const float px = pos[x_off];
    const float py = pos[x_off + 1];
    const float pz = pos[x_off + 2];

    // Initialize stress tensor to zero
    out[idx] = 0.0f;
    out[idx + blockDim.x * blockDim.y] = 0.0f;
    out[idx + 2 * blockDim.x * blockDim.y] = 0.0f;

    // Neighbor loop (grid-stride)
    for (long long i = idx; i <= gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) { // Change to i <=
        const float nx = pos[3LL * i];
        const float ny = pos[3LL * i + 1];
        const float nz = pos[3LL * i + 2];

        // Calculate distance vector
        const float dx = px - nx;
        const float dy = py - ny;
        const float dz = pz - nz;

        // Distance squared (squared to avoid sqrt)
        const float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 0.0f) {
            // Stress contribution from neighbor
            out[idx] += scale * ((dx * dx) / r2);
            out[idx + blockDim.x * blockDim.y] += scale * ((dy * dy) / r2);
            out[idx + 2 * blockDim.x * blockDim.y] += scale * ((dz * dz) / r2);
        }
    }

    __syncthreads();
}
