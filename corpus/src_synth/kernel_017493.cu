// task: Compute N rigid body inertias transformed by rotation matrices (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   M - number of rigid bodies
//        R - 4x4 transformation matrices for each body
//        I - 3x3 inertia tensors for each body
//        O - output tensor to store transformed inertias
// bounds: M > 0, R is aligned, I and O are aligned
// launch: blockDim.x = 16, blockDim.y = 16

__device__ void matmul3x3(float* A, float* B, float* C) {
    for (int k = 0; k < 3; ++k) {
        C[k] = A[0 * 3 + k] * B[0 * 3] + A[1 * 3 + k] * B[1 * 3] + A[2 * 3 + k] * B[2 * 3];
    }
}

extern "C" __global__ void kernel_entry(int M, float* R, float* I, float* O) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    float r00, r01, r02, r10, r11, r12, r20, r21, r22;
    matmul3x3(R + idx * 16 + 0 * 4, R + idx * 16 + 0, &r00);
    matmul3x3(R + idx * 16 + 1 * 4, R + idx * 16 + 1, &r11);
    matmul3x3(R + idx * 16 + 2 * 4, R + idx * 16 + 2, &r22);

    matmul3x3(R + idx * 16 + 0 * 4, R + idx * 16 + 1, &r01);
    matmul3x3(R + idx * 16 + 0 * 4, R + idx * 16 + 2, &r02);
    matmul3x3(R + idx * 16 + 1 * 4, R + idx * 16 + 0, &r10);
    matmul3x3(R + idx * 16 + 1 * 4, R + idx * 16 + 2, &r12);
    matmul3x3(R + idx * 16 + 2 * 4, R + idx * 16 + 0, &r20);
    matmul3x3(R + idx * 16 + 2 * 4, R + idx * 16 + 1, &r21);

    float o00 = r00 * I[idx * 9] + r01 * I[idx * 9 + 3] + r02 * I[idx * 9 + 6];
    float o01 = r00 * I[idx * 9 + 1] + r01 * I[idx * 9 + 4] + r02 * I[idx * 9 + 7];
    float o02 = r00 * I[idx * 9 + 2] + r01 * I[idx * 9 + 5] + r02 * I[idx * 9 + 8];

    float o10 = r10 * I[idx * 9] + r11 * I[idx * 9 + 3] + r12 * I[idx * 9 + 6];
    float o11 = r10 * I[idx * 9 + 1] + r11 * I[idx * 9 + 4] + r12 * I[idx * 9 + 7];
    float o12 = r10 * I[idx * 9 + 2] + r11 * I[idx * 9 + 5] + r12 * I[idx * 9 + 8];

    float o20 = r20 * I[idx * 9] + r21 * I[idx * 9 + 3] + r22 * I[idx * 9 + 6];
    float o21 = r20 * I[idx * 9 + 1] + r21 * I[idx * 9 + 4] + r22 * I[idx * 9 + 7];
    float o22 = r20 * I[idx * 9 + 2] + r21 * I[idx * 9 + 5] + r22 * I[idx * 9 + 8];

    O[idx * 9]   = o00;
    O[idx * 9 + 1] = o01;
    O[idx * 9 + 2] = o02;
    O[idx * 9 + 3] = o10;
    O[idx * 9 + 4] = o11;
    O[idx * 9 + 5] = o12;
    O[idx * 9 + 6] = o20;
    O[idx * 9 + 7] = o21;
    O[idx * 9 + 8] = o22;
}
