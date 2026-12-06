// task: Detect overlapping spheres (float radius, float3 positions).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   r1: radius of first sphere, p1: position of first sphere, r2: radius of second sphere, p2: position of second sphere
// bounds: none
// launch: grid-stride loop, 1 thread per pair of spheres

extern "C" __global__ void kernel_entry(float r1, float3 p1, float r2, float3 p2) {
    // Calculate squared distance between centers
    float dx = p2.x - p1.x;
    float dy = p2.y - p1.y;
    float dz = p2.z - p1.z;
    float distSquared = dx * dx + dy * dy + dz * dz;

    // Check for overlap
    if (distSquared <= (r1 + r2) * (r1 + r2)) {
        // Spheres overlap
        // Output logic here
    }
}
