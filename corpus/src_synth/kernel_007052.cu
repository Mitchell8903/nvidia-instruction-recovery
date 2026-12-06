// task: Calculate dihedral angles for all quadruplets in molecule (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   positions - float pointer to atomic coordinates, stride - int step between atoms
// bounds: positions points to valid memory; stride is positive; grid/block size is appropriate for molecule size
// launch: 1 block per quadruplet of atoms

extern "C" __global__ void kernel_entry(float* positions, int stride) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= stride * stride) return; // Out of bounds check

    long long a = index / (stride * stride);
    long long b = (index / stride) % stride;
    long long c = index % stride;
    long long d = (a * stride + b + 1) % (stride * stride);
    if (d >= stride) return; // Ensure d is a valid atom

    float x1 = positions[a * stride];
    float y1 = positions[a * stride + 1];
    float z1 = positions[a * stride + 2];
    float x2 = positions[b * stride];
    float y2 = positions[b * stride + 1];
    float z2 = positions[b * stride + 2];
    float x3 = positions[c * stride];
    float y3 = positions[c * stride + 1];
    float z3 = positions[c * stride + 2];
    float x4 = positions[d * stride];
    float y4 = positions[d * stride + 1];
    float z4 = positions[d * stride + 2];

    // Calculate vectors
    float v1x = x2 - x1;
    float v1y = y2 - y1;
    float v1z = z2 - z1;
    float v2x = x3 - x2;
    float v2y = y3 - y2;
    float v2z = z3 - z2;
    float v3x = x4 - x3;
    float v3y = y4 - y3;
    float v3z = z4 - z3;

    // Normalize vectors
    float norm_v1 = sqrtf(v1x * v1x + v1y * v1y + v1z * v1z);
    float norm_v2 = sqrtf(v2x * v2x + v2y * v2y + v2z * v2z);
    float norm_v3 = sqrtf(v3x * v3x + v3y * v3y + v3z * v3z);

    if (norm_v1 == 0 || norm_v2 == 0 || norm_v3 == 0) return; // Skip if any vector is zero

    v1x /= norm_v1;
    v1y /= norm_v1;
    v1z /= norm_v1;
    v2x /= norm_v2;
    v2y /= norm_v2;
    v2z /= norm_v2;
    v3x /= norm_v3;
    v3y /= norm_v3;
    v3z /= norm_v3;

    // Calculate dihedral angle
    float dot_product = v1x * v2x + v1y * v2y + v1z * v2z;
    float cross_product1x = v1y * v2z - v1z * v2y;
    float cross_product1y = v1z * v2x - v1x * v2z;
    float cross_product1z = v1x * v2y - v1y * v2x;
    float dot_product_cross_product1_dot_v3 = cross_product1x * v3x + cross_product1y * v3y + cross_product1z * v3z;

    float dihedral_angle = atan2f(dot_product_cross_product1_dot_v3, dot_product * norm_v3);
    if (dihedral_angle < 0) dihedral_angle += 2 * M_PI; // Ensure angle is positive

    // Store the dihedral angle
    positions[a * stride + 3] = dihedral_angle;
}
