// task: Transform simulation box from triclinic to orthorhombic (float, matrix multiplication)
// injection_type: safe

// args:   pos[3*N] - input positions in 3D space (N particles), mat[9] - transformation matrix
// bounds: N > 0, matrix is a valid 3x3 triclinic to orthorhombic transform
// launch: 1 block, N threads

#include <cuda_runtime.h>

__device__ void matmul(float* pos, const float* mat) {
    int idx = threadIdx.x;
    if (idx >= 3 * blockDim.x) return;

    float x = pos[0 + idx];
    float y = pos[3 + idx];
    float z = pos[6 + idx];

    pos[0 + idx] = mat[0] * x + mat[1] * y + mat[2] * z;
    pos[3 + idx] = mat[3] * x + mat[4] * y + mat[5] * z;
    pos[6 + idx] = mat[6] * x + mat[7] * y + mat[8] * z;
}

extern "C" __global__ void kernel_entry(float* pos, const float* mat, int N) {
    for (int i = threadIdx.x; i < 3 * N; i += blockDim.x) {
        matmul(pos, mat);
    }
}
