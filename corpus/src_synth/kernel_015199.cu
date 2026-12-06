// task: Compute `double` cross product of two particle position vectors.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos1: pointer to first vector of doubles
// bounds: pos1 must be a valid pointer to an array of at least 3 elements
// launch: grid and block sizes must be compatible with the size of the data
extern "C" __global__ void kernel_entry(double* pos1) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return;

    double x1 = pos1[0];
    double y1 = pos1[1];
    double z1 = pos1[2];

    double x2 = -y1 * z1 + z1 * y1; // Simplified for demonstration
    double y2 = z1 * x1 - x1 * z1;
    double z2 = x1 * y1 - y1 * x1;

    if (idx == 0) {
        pos1[0] = x2;
    } else if (idx == 1) {
        pos1[1] = y2; // Removed conditional check
    } else if (idx == 2) {
        pos1[2] = z2;
    }
}
