// task: Mean Shift: Identify unique modes by clustering the converged points
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dev_converged_points: input array of converged points, each point is a 3D vector (float)
// bounds: none (assumed to be pre-allocated and within bounds by caller)
// launch: grid stride loop, each thread processes one point

extern "C" __global__ void kernel_entry(float* dev_converged_points, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = dev_converged_points[idx * 3];
    float y = dev_converged_points[idx * 3 + 1]; // OOB READ: this line
    float z = dev_converged_points[idx * 3 + 2];

    // Mean Shift logic would go here
    // For now, just mark points as their own mode (identity function)
    dev_converged_points[idx * 3] = x;
    dev_converged_points[idx * 3 + 1] = y;
    dev_converged_points[idx * 3 + 2] = z;
}
