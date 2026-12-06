// task: Batched calculation of N 3x3 rotation matrices from Euler angles (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   R_out - output buffer for rotation matrices, angles - input buffer of Euler angles (floats)
// bounds: N must be a multiple of 32; angles array has at least N*3 elements
// launch: grid size should be (N/32 + 1), block size should be (32)

__device__ void rot_x(float angle, float *r) {
    r[0] = 1.0f;
    r[1] = 0.0f;
    r[2] = 0.0f;
    r[3] = 0.0f;
    r[4] = cos(angle);
    r[5] = -sin(angle);
    r[6] = 0.0f;
    r[7] = sin(angle);
    r[8] = cos(angle);
}

__device__ void rot_y(float angle, float *r) {
    r[0] = cos(angle);
    r[1] = 0.0f;
    r[2] = sin(angle);
    r[3] = 0.0f;
    r[4] = 1.0f;
    r[5] = 0.0f;
    r[6] = -sin(angle);
    r[7] = 0.0f;
    r[8] = cos(angle);
}

__device__ void rot_z(float angle, float *r) {
    r[0] = cos(angle);
    r[1] = -sin(angle);
    r[2] = 0.0f;
    r[3] = sin(angle);
    r[4] = cos(angle);
    r[5] = 0.0f;
    r[6] = 0.0f;
    r[7] = 0.0f;
    r[8] = 1.0f;
}

__device__ void matmul(float *a, float *b, float *c) {
    for (int i = 0; i < 3; ++i) {
        c[i] = a[i * 3] * b[0] + a[i * 3 + 1] * b[1] + a[i * 3 + 2] * b[2];
        c[i + 3] = a[i * 3] * b[3] + a[i * 3 + 1] * b[4] + a[i * 3 + 2] * b[5];
        c[i + 6] = a[i * 3] * b[6] + a[i * 3 + 1] * b[7] + a[i * 3 + 2] * b[8];
    }
}

extern "C" __global__ void kernel_entry(float *R_out, const float *angles, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float angle_x = angles[idx * 3];
    float angle_y = angles[idx * 3 + 1];
    float angle_z = angles[idx * 3 + 2];

    float r1[9], r2[9], r3[9];
    rot_x(angle_x, r1);
    rot_y(angle_y, r2);
    rot_z(angle_z, r3);

    matmul(r1, r2, R_out + idx * 9);

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
