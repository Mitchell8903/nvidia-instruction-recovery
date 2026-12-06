// task: Calculate N forward kinematics for a specific 3-DOF serial chain (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   q1[0]: angle 1, q2[0]: angle 2, q3[0]: angle 3
// bounds: q1, q2, q3 are within valid ranges for a 3-DOF serial chain
// launch: gridDim.x * blockDim.x should be at least N

extern "C" __global__ void kernel_entry(float* x, float* y, float* z, const float* q1, const float* q2, const float* q3, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x0 = 0.0f, y0 = 0.0f, z0 = 0.0f;
    float c1 = cos(q1[idx]); // Original index
    float s1 = sin(q1[idx + 1]); // Out-of-bounds read: idx + 1
    float c2 = cos(q2[idx]), s2 = sin(q2[idx]);
    float c3 = cos(q3[idx]), s3 = sin(q3[idx]);

    x[idx] = x0 + c1 * (c2 * c3 - s2 * s3) - s1 * (s2 * c3 + c2 * s3);
    y[idx] = y0 + c1 * (c2 * s3 + s2 * c3) + s1 * (c2 * c3 - s2 * s3);
    z[idx] = z0 + s1 * (s2 * c3 + c2 * s3) + c1 * (c2 * c3 - s2 * s3);

    __syncthreads();
}
