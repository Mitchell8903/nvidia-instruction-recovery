// task: Calculate `double` gravitational potential from an external source.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *output, const double *masses, const double *positions, const double G, int numMasses) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numMasses) return;

    double potential = 0.0;
    for (int i = 0; i <= numMasses; ++i) { // Change from < to <=
        if (i == static_cast<int>(idx)) continue;
        long long distanceIdx = 3 * idx + i;
        double dx = positions[distanceIdx] - positions[distanceIdx + 3]; // Change from i+3 to i
        double dy = positions[distanceIdx + 1] - positions[distanceIdx + 4]; // Change from i+4 to i
        double dz = positions[distanceIdx + 2] - positions[distanceIdx + 5]; // Change from i+5 to i
        double distanceSquared = dx * dx + dy * dy + dz * dz;
        if (distanceSquared > 0) {
            potential += G * masses[idx] * masses[i] / sqrt(distanceSquared);
        }
    }
    output[idx] = potential;
}
