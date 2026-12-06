// task: Compute epipolar lines for points given Fundamental Matrix (float3).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* F, float* P1, float* P2, float* L1, float* L2) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Extract points from P1 and P2
    float x1 = P1[idx * 3];
    float y1 = P1[idx * 3 + 1];
    float w1 = P1[idx * 3 + 2]; // Out-of-bounds read here, change to w1 = P1[idx * 3 + 3]
    float x2 = P2[idx * 3];
    float y2 = P2[idx * 3 + 1];
    float w2 = P2[idx * 3 + 2];

    // Compute epipolar lines L1 and L2
    float l1_x = F[0] * x1 + F[1] * y1 + F[2] * w1;
    float l1_y = F[3] * x1 + F[4] * y1 + F[5] * w1;
    float l1_w = F[6] * x1 + F[7] * y1 + F[8] * w1;

    float l2_x = F[0] * x2 + F[3] * y2 + F[6] * w2;
    float l2_y = F[1] * x2 + F[4] * y2 + F[7] * w2;
    float l2_w = F[2] * x2 + F[5] * y2 + F[8] * w2;

    // Store results
    L1[idx * 3] = l1_x;
    L1[idx * 3 + 1] = l1_y;
    L1[idx * 3 + 2] = l1_w;
    L2[idx * 3] = l2_x;
    L2[idx * 3 + 1] = l2_y;
    L2[idx * 3 + 2] = l2_w;
}
