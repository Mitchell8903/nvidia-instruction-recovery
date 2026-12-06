// task: Compute DLS IK for N 6-DOF arms with `double` precision, using L2 cache hints for Jacobian
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arms: pointer to arm configurations, each 6 elements (double), N arms
// bounds: N >= 1, arms[i] within valid double precision range for 6DOF configuration
// launch: gridDim.x * blockDim.x == N

extern "C" __global__ void kernel_entry(double* arms) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Example operation: Compute the norm of each arm configuration
    double norm = 0.0;
    for (int i = 0; i < 6; ++i) {
        norm += arms[idx * 6 + i] * arms[idx * 6 + i];
    }
    norm = sqrt(norm);

    // Example operation: Apply a transformation to the arm configuration
    double transformed[6];
    for (int i = 0; i < 6; ++i) {
        transformed[i] = arms[idx * 6 + i] * 2.0; // Simple scaling for demonstration
    }

    // Example operation: Write the transformed arm configuration back
    for (int i = 0; i < 6; ++i) {
        arms[idx * 6 + i] = transformed[i];
    }
}
