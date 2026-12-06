// task: Compute N 3D point cloud rigid body transformations (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* in_points,    // Input points (N x 3)
    float* out_points,   // Output points (N x 3)
    float* transform,   // Transformation matrix (4 x 4)
    int N                 // Number of points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x = in_points[idx * 3];
        float y = in_points[idx * 3 + 1];
        float z = in_points[idx * 3 + 2];

        out_points[idx * 3] = transform[0] * x + transform[4] * y + transform[8] * z + transform[12]; // OOB read here
        out_points[idx * 3 + 1] = transform[1] * x + transform[5] * y + transform[9] * z + transform[13];
        out_points[idx * 3 + 2] = transform[2] * x + transform[6] * y + transform[10] * z + transform[14];
    }
}
