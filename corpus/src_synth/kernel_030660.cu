// task: FEM 2D element stiffness matrix assembly (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int ne, int nnodes, float *K, float *A, float *B, float *C, char *D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ne * 3) return;

    int e = idx / 3;
    int n1 = e * nnodes;
    int n2 = n1 + 1;
    int n3 = n1 + 2;

    float a11, a12, a13, a22, a23, a33;
    __shared__ float sA[9];
    __shared__ float sB[3], sC[3];

    // Load data into shared memory
    sA[0] = A[n1]; sA[1] = A[n2]; sA[2] = A[n3];
    sA[3] = B[n1]; sA[4] = B[n2]; sA[5] = B[n3];
    sA[6] = C[n1]; sA[7] = C[n2]; sA[8] = C[n3];

    // Compute stiffness matrix elements
    a11 = sA[0] * sB[0] + sA[1] * sB[1] + sA[2] * sB[2];
    a12 = sA[0] * sC[0] + sA[1] * sC[1] + sA[2] * sC[2];
    a13 = sA[0] * sB[0] + sA[1] * sB[1] + sA[2] * sB[2];
    a22 = sA[3] * sB[0] + sA[4] * sB[1] + sA[5] * sB[2];
    a23 = sA[3] * sC[0] + sA[4] * sC[1] + sA[5] * sC[2];
    a33 = sA[6] * sB[0] + sA[7] * sB[1] + sA[8] * sB[2];

    // Store results in global memory
    K[e * 9 + 0] = a11; K[e * 9 + 1] = a12; K[e * 9 + 2] = a13;
    K[e * 9 + 3] = a22; K[e * 9 + 4] = a23; K[e * 9 + 5] = a33;
    K[e * 9 + 6] = a11; K[e * 9 + 7] = a12; K[e * 9 + 8] = a13;

    if (threadIdx.x < 4) { __syncthreads(); } // Divergent barrier
}
