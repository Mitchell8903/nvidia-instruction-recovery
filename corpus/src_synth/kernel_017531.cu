// task: Compute N analytical Jacobians for a custom 3-DOF robot (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N - number of Jacobian computations to perform, q1, q2, q3 - joint angles in radians, J - output Jacobian matrix
// bounds: N must be a multiple of blockDim.x * gridDim.x
// launch: Must be launched with gridDim.x * blockDim.x >= N

__device__ float sine(float x) {
    return sinf(x);
}

__device__ float cosine(float x) {
    return cosf(x);
}

extern "C" __global__ void kernel_entry(int N, const float* q1, const float* q2, const float* q3, float* J) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    // Jacobian matrix for a 3-DOF robot with three joint angles
    float J11 = cosine(q2[idx]) * cosine(q3[idx]);
    float J12 = -sine(q2[idx]);
    float J13 = 0;

    float J21 = sine(q2[idx]) * cosine(q3[idx]);
    float J22 = cosine(q2[idx]);
    float J23 = 0;

    float J31 = 0;
    float J32 = 0;
    float J33 = 0;

    // Fill the Jacobian matrix
    J[idx * 9 + 0] = J11; J[idx * 9 + 1] = J12; J[idx * 9 + 2] = J13;
    J[idx * 9 + 3] = J21; J[idx * 9 + 4] = J22; J[idx * 9 + 5] = J23;
    J[idx * 9 + 6] = J31; J[idx * 9 + 7] = J32; J[idx * 9 + 8] = J33;

    // Out-of-bounds write vulnerability
    J[idx * 9 + 9] = 0.0f; // Writing to an index one past the allocated range
}
