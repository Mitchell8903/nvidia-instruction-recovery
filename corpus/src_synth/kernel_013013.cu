// task: Matrix general multiplication (C=A*B) using int8 inputs and int8 output with re-quantization
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, a - quantization factor for A, b - quantization factor for B
// bounds: A is MxK, B is KxN, C is MxN, all matrices are row-major order
// launch: grid-stride loop, block size (16, 16), shared memory usage within limits

extern "C" __global__ void kernel_entry(int8_t* A, int8_t* B, int8_t* C, int a, int b) {
    const int M = blockDim.y * gridDim.y;
    const int N = blockDim.x * gridDim.x;
    const int K = blockDim.x * gridDim.z;

    __shared__ int32_t sA[16][17]; // extra row for partial sums
    __shared__ int32_t sB[16][17];

    const int tx = threadIdx.x % 16;
    const int ty = threadIdx.y;
    const int tileX = blockIdx.x * blockDim.x;
    const int tileY = blockIdx.y * blockDim.y;
    const int tileK = blockIdx.z * blockDim.z;

    int32_t sum = 0;

    for (int k = 0; k < K; k += blockDim.z) {
        int ia = tileY + ty;
        int ib = tileK + k;
        if (ia < M && ib < K) {
            sA[ty][tx] = static_cast<int32_t>(A[ia * K + ib]) * a;
        } else {
            sA[ty][tx] = 0;
        }
        int ibb = tileK + k + blockDim.z;
        if (ibb < K && ia < M) {
            sB[ty][tx] = static_cast<int32_t>(B[ia * K + ibb]) * b;
        } else {
            sB[ty][tx] = 0;
        }
        __syncthreads();

        if (threadIdx.x % 16 < blockDim.z) { // divergent_thread
            for (int kk = 0; kk < blockDim.z; ++kk) {
                sum += sA[ty][kk] * sB[kk][tx];
            }
        }
        __syncthreads();
    }

    int ic = tileY + ty;
    int jc = tileX + tx;
    if (ic < M && jc < N) {
        C[ic * N + jc] = static_cast<int8_t>(sum);
    }
}
