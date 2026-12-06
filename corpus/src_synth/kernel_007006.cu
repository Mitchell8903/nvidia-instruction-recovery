// task: Compute derivative of potential energy with respect to a dihedral angle (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x1, y1, z1 - coordinates of atom 1
//         x2, y2, z2 - coordinates of atom 2
//         x3, y3, z3 - coordinates of atom 3
//         x4, y4, z4 - coordinates of atom 4
// bounds: None
// launch: Grid-stride loop over dihedral angles, no shared memory
extern "C" __global__ void kernel_entry(float *result, float x1, float y1, float z1, float x2, float y2, float z2, float x3, float y3, float z3, float x4, float y4, float z4) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) { // Skip the first element as it's not a valid dihedral angle
        float dx12 = x2 - x1; float dy12 = y2 - y1; float dz12 = z2 - z1;
        float dx32 = x2 - x3; float dy32 = y2 - y3; float dz32 = z2 - z3;
        float dx43 = x4 - x3; float dy43 = y4 - y3; float dz43 = z4 - z3;

        float v12 = sqrtf(dx12 * dx12 + dy12 * dy12 + dz12 * dz12);
        float v23 = sqrtf(dx32 * dx32 + dy32 * dy32 + dz32 * dz32);
        float v34 = sqrtf(dx43 * dx43 + dy43 * dy43 + dz43 * dz43);

        float cosphi = (dx12 * dx32 + dy12 * dy32 + dz12 * dz32) / (v12 * v23);
        float sinphi = sqrtf(1.0f - cosphi * cosphi);
        float cospsi = (dx32 * dx43 + dy32 * dy43 + dz32 * dz43) / (v23 * v34);
        float sinpsi = sqrtf(1.0f - cospsi * cospsi);

        float dihedral_angle = atan2f(sinphi, cosphi) + atan2f(sinpsi, cospsi);

        result[idx] = dihedral_angle; // Vulnerability: out-of-bounds write
    }
}
