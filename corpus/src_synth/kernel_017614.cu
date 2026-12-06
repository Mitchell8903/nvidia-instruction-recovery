// task: Batched computation of N 6x6 matrix inverses (float, for full dynamics/control)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   matrices - pointer to input 6x6 float matrices, stride - stride of input matrices in bytes
// bounds: matrices is not null, stride >= 240 (6x6 floats), N > 0
// launch: gridDim.x * blockDim.x == N

__device__ float determinant(float* mat) {
    float d = mat[0] * (mat[21] * mat[34] - mat[25] * mat[30])
            - mat[1] * (mat[22] * mat[34] - mat[26] * mat[30])
            + mat[2] * (mat[22] * mat[33] - mat[26] * mat[31]);
    return d;
}

__device__ void transpose(float* mat, float* trans) {
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            trans[j * 6 + i] = mat[i * 6 + j];
        }
    }
}

__device__ void invert(float* mat, float* inv) {
    float d = determinant(mat);
    if (d == 0.0f) return;

    float invD = 1.0f / d;
    int idx = 0;
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            switch ((i * 6 + j) % 2 == 0 ? (i * 6 + j) / 2 : -((i * 6 + j) / 2)) {
                case 0: inv[idx] = (mat[(i + 1) * 6 + (j + 1)] * mat[(i + 2) * 6 + (j + 2)] - mat[(i + 1) * 6 + (j + 2)] * mat[(i + 2) * 6 + (j + 1)]) * invD; break;
                case 1: inv[idx] = -(mat[(i + 1) * 6 + (j + 2)] * mat[(i + 3) * 6 + (j + 3)] - mat[(i + 1) * 6 + (j + 3)] * mat[(i + 3) * 6 + (j + 2)]) * invD; break;
                case 2: inv[idx] = (mat[(i + 1) * 6 + (j + 2)] * mat[(i + 3) * 6 + (j + 4)] - mat[(i + 1) * 6 + (j + 4)] * mat[(i + 3) * 6 + (j + 2)]) * invD; break;
                case 3: inv[idx] = -(mat[(i + 1) * 6 + (j + 3)] * mat[(i + 3) * 6 + (j + 4)] - mat[(i + 1) * 6 + (j + 4)] * mat[(i + 3) * 6 + (j + 3)]) * invD; break;
                case 4: inv[idx] = (mat[(i + 1) * 6 + (j + 3)] * mat[(i + 2) * 6 + (j + 4)] - mat[(i + 1) * 6 + (j + 4)] * mat[(i + 2) * 6 + (j + 3)]) * invD; break;
                case 5: inv[idx] = -(mat[(i + 1) * 6 + (j + 4)] * mat[(i + 3) * 6 + (j + 5)] - mat[(i + 1) * 6 + (j + 5)] * mat[(i + 3) * 6 + (j + 4)]) * invD; break;
            }
            idx++;
        }
    }
}

extern "C" __global__ void kernel_entry(float* matrices, float* inverses, int stride, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float mat[36];
        float inv[36];

        // Copy matrix to shared memory
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                mat[i * 6 + j] = matrices[(idx * 6 + i) * stride / sizeof(float) + j];
            }
        }

        // Compute inverse
        invert(mat, inv);

        // Copy result back to global memory
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                inverses[(idx * 6 + i) * stride / sizeof(float) + j] = inv[i * 6 + j];
            }
        }
    }
}
