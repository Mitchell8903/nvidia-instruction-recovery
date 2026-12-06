// task: Update orbital gradients for geometry optimization (double).
// injection_type: safe

#include <cuda_runtime.h>

__device__ double calculateGradient(double pos1, double pos2) {
    return (pos1 - pos2) / (pos1 + pos2);
}

extern "C" __global__ void kernel_entry(
    double* d_positions,
    double* d_gradients,
    int numAtoms
) {
    const long long atomIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomIdx < numAtoms) {
        double gradient = 0.0;
        for (int j = 0; j < numAtoms; ++j) {
            if (j != atomIdx) {
                gradient += calculateGradient(d_positions[2 * atomIdx], d_positions[2 * j]);
            }
        }
        d_gradients[atomIdx] = gradient;
    }
}
