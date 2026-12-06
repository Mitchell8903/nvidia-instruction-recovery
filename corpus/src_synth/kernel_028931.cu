// task: Apply 2D affine transformation to points (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input points with shape (N, 3) [in]
//         A - 2x3 affine transformation matrix [in]
//         N - number of points [in]
// bounds: N > 0
// launch: N blocks, each block processes one point
extern "C" __global__ void kernel_entry(float* points, const float* A, int N) {
    int idx = blockIdx.x;
    if (idx >= N) return;

    // Extract point coordinates
    float x = points[idx * 3 + 0];
    float y = points[idx * 3 + 1];

    // Apply affine transformation
    float x_new = A[0] * x + A[1] * y + A[2];
    float y_new = A[3] * x + A[4] * y + A[5];

    // Store transformed point without synchronization
    points[idx * 3 + 0] = x_new;
    points[idx * 3 + 1] = y_new;
}
