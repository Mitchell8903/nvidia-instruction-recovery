// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, with `__shfl_sync` for value distribution)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float shfl_down(float var, unsigned int delta) {
    return __shfl_sync(0xFFFFFFFF, var, delta);
}

extern "C" __global__ void kernel_entry(
    const int* rowPtrA, const int* colIndA, const float* valA,
    const int* rowPtrB, const int* colIndB, const float* valB,
    int* rowPtrC, int* colIndC, float* valC,
    int M, int N, int K
) {
    extern __shared__ float s_val[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= M || j >= N) return;

    rowPtrC[i] = 0;
    // Removed __syncthreads()

    for (int k = 0; k < K; k++) {
        float sum = 0.0f;
        int ia = shfl_down(rowPtrA[min(i + blockDim.y * blockIdx.y, M - 1)], threadIdx.x);
        int ib = shfl_down(colIndB[min(k + blockDim.x * blockIdx.x, N - 1)], threadIdx.y);

        while (ia < rowPtrA[min(i + blockDim.y * blockIdx.y + 1, M)] && ib < colIndB[min(k + blockDim.x * blockIdx.x + 1, N)]) {
            if (colIndA[ia] == colIndB[ib]) {
                sum += valA[ia] * valB[ib];
                ia = shfl_down(rowPtrA[min(i + blockDim.y * blockIdx.y + 1, M - 1)], threadIdx.x);
                ib = shfl_down(colIndB[min(k + blockDim.x * blockIdx.x + 1, N - 1)], threadIdx.y);
            } else if (colIndA[ia] < colIndB[ib]) {
                ia = shfl_down(rowPtrA[min(i + blockDim.y * blockIdx.y + 1, M - 1)], threadIdx.x);
            } else {
                ib = shfl_down(colIndB[min(k + blockDim.x * blockIdx.x + 1, N - 1)], threadIdx.y);
            }
        }

        s_val[threadIdx.x] = sum;
        __syncthreads();

        int count = 0;
        for (int t = 0; t < blockDim.x; t++) {
            if (s_val[t] != 0.0f) count++;
        }
        __syncthreads();

        rowPtrC[i + 1] += count;
        __syncthreads();

        int start = atomicAdd(&rowPtrC[i], count);
        for (int t = 0; t < blockDim.x; t++) {
            if (s_val[t] != 0.0f) {
                colIndC[start + t] = k;
                valC[start + t] = s_val[t];
            }
        }
    }
}
