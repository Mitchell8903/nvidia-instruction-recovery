// task: Compute Jacobian Transpose IK for a 7-DOF arm, 100 iterations (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* q, double* J, double* Jt, int numIters) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 10) return; // 7-DOF arm, iterating over all joints

    for (int iter = 0; iter < numIters; ++iter) {
        double J_elem = J[idx * 10 + idx];
        Jt[idx] += J_elem;
    }
}
