// task: Compute homography matrix from 4 pairs (float32, direct linear transformation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   H_out - output homography matrix (float32, 3x3)
//        p1_in - input point 1 coordinates (float32, 4)
//        p2_in - input point 2 coordinates (float32, 4)
//        p3_in - input point 3 coordinates (float32, 4)
//        p4_in - input point 4 coordinates (float32, 4)
// bounds: none
// launch: grid-stride loop; 1 block with 4 threads
extern "C" __global__ void kernel_entry(float* H_out, const float* p1_in, const float* p2_in, const float* p3_in, const float* p4_in) {
    int idx = threadIdx.x;

    if (idx >= 9) return; // homography matrix is 3x3

    // extract input points
    const float x1 = p1_in[0];
    const float y1 = p1_in[1];
    const float x2 = p2_in[0];
    const float y2 = p2_in[1];
    const float x3 = p3_in[0];
    const float y3 = p3_in[1];
    const float x4 = p4_in[0];
    const float y4 = p4_in[1];

    // construct the linear system matrix
    float A[9][9] = {0};
    A[idx][0] = -x1;
    A[idx][1] = -y1;
    A[idx][2] = -1;
    A[idx][3] = x1 * x2;
    A[idx][4] = y1 * x2;
    A[idx][5] = x2;
    A[idx][6] = x1 * y2;
    A[idx][7] = y1 * y2;
    A[idx][8] = y2;

    // construct the right-hand side vector
    float b[9];
    if (idx == 0) b[0] = p2_in[2];
    else if (idx == 1) b[1] = p2_in[3];
    else if (idx == 2) b[2] = 1;
    else if (idx == 3) b[3] = p4_in[2];
    else if (idx == 4) b[4] = p4_in[3];
    else if (idx == 5) b[5] = 1;
    else if (idx == 6) b[6] = p3_in[2];
    else if (idx == 7) b[7] = p3_in[3];
    else if (idx == 8) b[8] = 1;

    // solve the linear system using Gaussian elimination
    for (int i = idx; i < 9; ++i) {
        float max_row = A[i][i];
        int max_idx = i;
        for (int j = i + 1; j < 9; ++j) {
            if (fabs(A[j][i]) > fabs(max_row)) {
                max_row = A[j][i];
                max_idx = j;
            }
        }
        if (max_idx != i) {
            float temp[9];
            memcpy(temp, A[i], sizeof(float) * 9);
            memcpy(A[i], A[max_idx], sizeof(float) * 9);
            memcpy(A[max_idx], temp, sizeof(float) * 9);
            float t = b[i];
            b[i] = b[max_idx];
            b[max_idx] = t;
        }
        for (int j = i + 1; j < 9; ++j) {
            A[j][i] /= A[i][i];
        }
        b[i] /= A[i][i];
        for (int j = i + 1; j < 9; ++j) {
            for (int k = i + 1; k < 9; ++k) {
                A[j][k] -= A[j][i] * A[i][k];
            }
            b[j] -= A[j][i] * b[i];
        }
    }

    // back substitution
    float x[9];
    for (int i = 8; i >= 0; --i) {
        x[i] = b[i];
        for (int j = i + 1; j < 9; ++j) {
            x[i] -= A[i][j] * x[j];
        }
    }

    // write the solution to output
    H_out[idx] = x[idx];
}
