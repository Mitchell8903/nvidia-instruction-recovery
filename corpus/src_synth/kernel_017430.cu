// task: Batched FK for N 3-DOF planar arms using 2D transforms (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   T1 - transformation matrix of the first link
//        T2 - transformation matrix of the second link
//        T3 - transformation matrix of the third link
// bounds: None
// launch: N 3-DOF planar arms, each with a batch size B
extern "C" __global__ void kernel_entry(float* T1, float* T2, float* T3) {
    int b = blockIdx.x; // Batch index
    int n = threadIdx.x; // Link index

    if (n >= 3) return;

    // Load transformation matrices for the current batch and link
    float t1_00 = T1[b * 9 + n * 3 + 0];
    float t1_01 = T1[b * 9 + n * 3 + 1];
    float t1_10 = T1[b * 9 + n * 3 + 2];
    float t1_11 = T1[b * 9 + n * 3 + 3];

    float t2_00 = T2[b * 9 + n * 3 + 0];
    float t2_01 = T2[b * 9 + n * 3 + 1];
    float t2_10 = T2[b * 9 + n * 3 + 2];
    float t2_11 = T2[b * 9 + n * 3 + 3];

    float t3_00 = T3[b * 9 + n * 3 + 0];
    float t3_01 = T3[b * 9 + n * 3 + 1];
    float t3_10 = T3[b * 9 + n * 3 + 2];
    float t3_11 = T3[b * 9 + n * 3 + 3];

    // Compute the overall transformation matrix for the current link
    float result_00 = t1_00 * t2_00 + t1_01 * t3_00;
    float result_01 = t1_00 * t2_01 + t1_01 * t3_01;
    float result_10 = t1_10 * t2_00 + t1_11 * t3_00;
    float result_11 = t1_10 * t2_01 + t1_11 * t3_01;

    // Store the resulting transformation matrix
    T1[b * 9 + n * 3 + 0] = result_00;
    T1[b * 9 + n * 3 + 3] = result_11; // Swap this line with the next one
    T1[b * 9 + n * 3 + 1] = result_01;
    T1[b * 9 + n * 3 + 2] = result_10;
}
