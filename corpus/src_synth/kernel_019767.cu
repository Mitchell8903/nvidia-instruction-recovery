// task: Compute Homography from 4 point matches using robust M-estimator (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void compute_homography_row(float* src1, float* src2, float* weights, int idx, float* out) {
    const int points = 4;
    float A[8 * points];
    for (int i = 0; i < points; ++i) {
        A[i * 8] = src1[2 * i] * src2[idx * 2 + 0]; // OOB read: idx * 2 + 0
        A[i * 8 + 1] = src1[2 * i] * src2[idx * 2 + 1];
        A[i * 8 + 2] = src1[2 * i] * weights[idx];
        A[i * 8 + 3] = src1[2 * i];
        A[i * 8 + 4] = src1[2 * i + 1] * src2[idx * 2 + 0]; // OOB read: idx * 2 + 0
        A[i * 8 + 5] = src1[2 * i + 1] * src2[idx * 2 + 1];
        A[i * 8 + 6] = src1[2 * i + 1] * weights[idx];
        A[i * 8 + 7] = src1[2 * i + 1];
    }
    
    float b[points];
    for (int i = 0; i < points; ++i) {
        b[i] = src2[idx * 2 + 0] * weights[idx] - src1[i * 2 + 0];
    }
    
    // Solve the linear system using LU decomposition
    float B[8];
    for (int j = 0; j < 8; ++j) {
        B[j] = A[j];
    }

    float pivot, temp;
    for (int k = 0; k < 7; ++k) {
        pivot = B[k * 8 + k];
        for (int i = k + 1; i < 8; ++i) {
            temp = B[i * 8 + k] / pivot;
            for (int j = k; j < 8; ++j) {
                B[i * 8 + j] -= temp * B[k * 8 + j];
            }
        }
    }

    float X[8];
    for (int i = 7; i >= 0; --i) {
        X[i] = B[i * 8 + 8];
        for (int j = i + 1; j < 8; ++j) {
            X[i] -= B[i * 8 + j] * X[j];
        }
        X[i] /= B[i * 8 + i];
    }

    out[idx * 3 + 0] = X[0];
    out[idx * 3 + 1] = X[4];
    out[idx * 3 + 2] = X[6];
}

extern "C" __global__ void kernel_entry(float* in_src1, float* in_src2, float* out_homography, float* in_weights) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        compute_homography_row(in_src1, in_src2, in_weights, idx, out_homography);
    }
}
