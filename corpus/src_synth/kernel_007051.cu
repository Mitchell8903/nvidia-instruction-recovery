// task: Calculate bond angles for all triplets in molecule (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* angles, int numAtoms) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numAtoms) return;

    for (long long j = i + 1; j <= numAtoms; ++j) { // Shifted read index by +1
        for (long long k = j + 1; k < numAtoms; ++k) {
            float dx1 = positions[i * 3] - positions[j * 3];
            float dy1 = positions[i * 3 + 1] - positions[j * 3 + 1];
            float dz1 = positions[i * 3 + 2] - positions[j * 3 + 2];

            float dx2 = positions[k * 3] - positions[j * 3];
            float dy2 = positions[k * 3 + 1] - positions[j * 3 + 1];
            float dz2 = positions[k * 3 + 2] - positions[j * 3 + 2];

            float len1 = sqrtf(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
            float len2 = sqrtf(dx2 * dx2 + dy2 * dy2 + dz2 * dz2);

            float dotProduct = dx1 * dx2 + dy1 * dy2 + dz1 * dz2;
            angles[i * numAtoms * (numAtoms - 1) / 2 + j * (numAtoms - i - 1) + k] = acos(dotProduct / (len1 * len2)) * 57.2958f; // Convert radians to degrees
        }
    }
}
