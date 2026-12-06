// task: Update float firefly positions with a variant of FA using different attenuation
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos (float4*): Pointer to firefly positions
// bounds: pos is valid for all threads, each thread handles one firefly
// launch: grid-stride loop over all fireflies

extern "C" __global__ void kernel_entry(float4 *pos) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float4 &p = pos[idx];

    // Example attenuation function: inverse square law
    float distanceSquared = p.x * p.x + p.y * p.y + p.z * p.z;
    if (distanceSquared == 0.0f) return; // Avoid division by zero

    float attenuation = 1.0f / distanceSquared;

    // Update position with attenuated values
    p.x += (p.x - p.w) * attenuation;
    p.y += (p.y - p.w) * attenuation;
    p.z += (p.z - p.w + 1.0f) * attenuation; // Out-of-bounds read
}
