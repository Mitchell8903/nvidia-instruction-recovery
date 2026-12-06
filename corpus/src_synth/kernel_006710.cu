// task: Compute Lennard-Jones forces using a tabulated potential (float3, texture lookup).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos (float3), vel (float3), acc (float3)
// bounds: pos is within the grid dimensions, vel/acc are initialized to zero
// launch: grid size matches spatial domain, block size must be 1x1x1

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Lennard-Jones potential parameters
    const float epsilon = 1.0f;
    const float sigma = 1.0f;
    const float cutoff = 3.0f * sigma;

    for (int j = idx + 1; j < n; ++j) {
        // Compute distance between particles i and j
        float3 r = {pos[3 * idx], pos[3 * idx + 1], pos[3 * idx + 2]};
        float3 s = {pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]};
        float drx = s.x - r.x;
        float dry = s.y - r.y;
        float drz = s.z - r.z;

        // Apply periodic boundary conditions
        if (fabs(drx) > cutoff) drx -= copysign(cutoff, drx);
        if (fabs(dry) > cutoff) dry -= copysign(cutoff, dry);
        if (fabs(drz) > cutoff) drz -= copysign(cutoff, drz);

        float r2 = drx * drx + dry * dry + drz * drz;
        if (r2 < cutoff * cutoff) {
            float rsq6 = r2 * r2 * r2;
            float rsq12 = rsq6 * rsq6;
            float force = 4.0f * epsilon * ((sigma * sigma / r2) * ((sigma * sigma / r2) - 2.0f)) / rsq12;
            float fpx = drx * force;
            float fpy = dry * force;
            float fpz = drz * force;

            // Update accelerations
            atomicAdd(&acc[3 * idx], fpx);
            atomicAdd(&acc[3 * idx + 1], fpy);
            atomicAdd(&acc[3 * idx + 2], fpz);

            atomicAdd(&acc[3 * j], -fpx);
            atomicAdd(&acc[3 * j + 1], -fpy);
            atomicAdd(&acc[3 * j + 2], -fpz);
        }
    }
}
