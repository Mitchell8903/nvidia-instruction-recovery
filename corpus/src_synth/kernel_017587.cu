// task: Calculate N angular velocities of end-effectors using orientation Jacobians (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   J: Nx6 float matrix of orientation Jacobians, qd: N float array of joint velocities, w: N float array to store angular velocities
// bounds: J is a valid 2D float array with dimensions (N, 6), qd is a valid 1D float array with length N, w is a valid 1D float array with length N
// launch: <N, 1, 1>

__device__ void calculateAngularVelocity(const float* J, const float* qd, float* w, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float wx = 0.0f, wy = 0.0f, wz = 0.0f;
    for (int i = 0; i <= 6; ++i) { // Change 'if (i < 6)' to 'if (i <= 6)'
        int jIdx = idx * 6 + i;
        wx += J[jIdx] * qd[i]; // Add out-of-bounds read here
    }
    w[idx] = wx; // Assuming the angular velocity is the x-component of the resulting vector
}

extern "C" __global__ void kernel_entry(const float* J, const float* qd, float* w, int N) {
    calculateAngularVelocity(J, qd, w, N);
}
