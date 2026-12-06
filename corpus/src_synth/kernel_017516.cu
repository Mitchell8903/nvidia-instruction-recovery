// task: Batched 4x4 HTM inverse using `float` and `__fdividef`
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix of shape (batch, 4, 4), B - output matrix of shape (batch, 4, 4)
// bounds: A and B have dimensions that allow for valid batched operations
// launch: Grid and block sizes are chosen to handle the batch dimension
extern "C" __global__ void kernel_entry(float* A, float* B) {
    long long const batch_size = gridDim.x * blockDim.x;
    long long const idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < batch_size) {
        float a11 = A[idx * 16];
        float a12 = A[idx * 16 + 1];
        float a13 = A[idx * 16 + 2];
        float a14 = A[idx * 16 + 3];
        float a21 = A[idx * 16 + 4];
        float a22 = A[idx * 16 + 5];
        float a23 = A[idx * 16 + 6];
        float a24 = A[idx * 16 + 7];
        float a31 = A[idx * 16 + 8];
        float a32 = A[idx * 16 + 9];
        float a33 = A[idx * 16 + 10];
        float a34 = A[idx * 16 + 11];
        float a41 = A[idx * 16 + 12];
        float a42 = A[idx * 16 + 13];
        float a43 = A[idx * 16 + 14];
        float a44 = A[idx * 16 + 15];

        float det = __fdividef(a11 * (a22 * a33 * a44 - a23 * a32 * a44 - a24 * a33 * a42 + a23 * a34 * a42 + a24 * a32 * a43 - a23 * a34 * a43) -
                              a12 * (a21 * a33 * a44 - a23 * a31 * a44 - a24 * a33 * a41 + a23 * a34 * a41 + a24 * a31 * a43 - a23 * a34 * a43) +
                              a13 * (a21 * a32 * a44 - a22 * a31 * a44 - a24 * a32 * a41 + a22 * a34 * a41 + a24 * a31 * a42 - a22 * a34 * a42) -
                              a14 * (a21 * a32 * a43 - a22 * a31 * a43 - a23 * a32 * a41 + a22 * a33 * a41 + a23 * a31 * a42 - a22 * a33 * a42),
                             __fdividef(a11 * a11 + a12 * a12 + a13 * a13 + a14 * a14, 1.0));

        B[idx * 16] = __fdividef(a14 * det, 1.0);
        B[idx * 16 + 1] = -__fdividef(a13 * det, 1.0);
        B[idx * 16 + 2] = __fdividef(a12 * det, 1.0);
        B[idx * 16 + 3] = -__fdividef(a11 * det, 1.0);
        B[idx * 16 + 4] = -__fdividef(a24 * det, 1.0);
        B[idx * 16 + 5] = __fdividef(a23 * det, 1.0);
        B[idx * 16 + 6] = -__fdividef(a22 * det, 1.0);
        B[idx * 16 + 7] = __fdividef(a21 * det, 1.0);
        B[idx * 16 + 8] = __fdividef(a34 * det, 1.0);
        B[idx * 16 + 9] = -__fdividef(a33 * det, 1.0);
        B[idx * 16 + 10] = __fdividef(a32 * det, 1.0);
        B[idx * 16 + 11] = -__fdividef(a31 * det, 1.0);
        B[idx * 16 + 12] = -__fdividef(a44 * det, 1.0);
        B[idx * 16 + 13] = __fdividef(a43 * det, 1.0);
        B[idx * 16 + 14] = -__fdividef(a42 * det, 1.0);
        B[idx * 16 + 15] = __fdividef(a41 * det, 1.0);
    }
}
