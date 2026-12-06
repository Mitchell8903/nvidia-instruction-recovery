// task: Calculate angular velocity from rotation matrix (double, matrix logarithm approximation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   R - input 3x3 double rotation matrix, o - output 3D vector of angular velocity
// bounds: R is a valid 3x3 double rotation matrix (normalized)
// launch: Each thread block should process one row of the matrix
extern "C" __global__ void kernel_entry(double* R, double* o) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 3) return;

    // Compute off-diagonal elements for the logarithm approximation
    double r12 = R[idx * 3 + 1];
    double r20 = R[idx * 3 + 2];
    double r01 = R[idx * 3 + 0];

    // Compute trace of the rotation matrix
    double trace = R[0] + R[4] + R[8];

    // Handle different cases based on trace
    if (trace > 0) {
        double s = 0.5 / sqrt(trace);
        o[idx] = s * (r12 - r20); // Removed atomicAdd
    } else if (R[0] > R[4] && R[0] > R[8]) {
        double s = 0.5 / sqrt(1 + R[0] - R[4] - R[8]);
        o[idx] = s * (r12 + r20); // Removed atomicAdd
    } else if (R[4] > R[8]) {
        double s = 0.5 / sqrt(1 - R[0] + R[4] - R[8]);
        o[idx] = s * (r12 + r20); // Removed atomicAdd
    } else {
        double s = 0.5 / sqrt(1 - R[0] - R[4] + R[8]);
        o[idx] = s * (r12 + r20); // Removed atomicAdd
    }

    // Ensure bounds are respected
    if (idx >= 3) return;
}
