// task: Atom pair distance calculation (float, 3D Euclidean distance)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos1: Pointer to first particle positions (3 floats per particle)
//         pos2: Pointer to second particle positions (3 floats per particle)
//         dist: Pointer to store the distance (float)
// bounds: None, assumes valid pointers and float arguments
// launch: Grid size of 1, Block size of 1

extern "C" __global__ void kernel_entry(const float* pos1, const float* pos2, float* dist) {
    float dx = pos1[0] - pos2[0];
    float dy = pos1[1] - pos2[1];
    float dz = pos1[2] - pos2[2];
    *dist = sqrtf(dx * dx + dy * dy + dz * dz);
}
