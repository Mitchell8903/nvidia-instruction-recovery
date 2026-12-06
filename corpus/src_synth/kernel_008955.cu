// task: Compute Needleman-Wunsch scores with `short` using `__shfl_xor_sync` for reductions (protein)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seqA: pointer to the first sequence, seqB: pointer to the second sequence, M: length of seqA, N: length of seqB, scoreMatrix: output matrix for scores
// bounds: 0 <= i < M, 0 <= j < N, M and N are positive integers
// launch: grid-stride loop over (i, j), with block size (16, 16)
extern "C" __global__ void kernel_entry(const short* seqA, const short* seqB, short* scoreMatrix, int M, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= M || j >= N) return;

    __shared__ short shMem[16][16];

    short match = seqA[i] == seqB[j] ? 2 : -1;
    shMem[threadIdx.x][threadIdx.y] = max(
        max(shMem[threadIdx.x - 1][threadIdx.y] + (-1), shMem[threadIdx.x][threadIdx.y - 1] + (-1)),
        shMem[threadIdx.x - 1][threadIdx.y - 1] + match
    );

    if (threadIdx.x < 8) __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {
            shMem[threadIdx.x][threadIdx.y] = max(shMem[threadIdx.x][threadIdx.y], shMem[threadIdx.x + s][threadIdx.y]);
        }
        __syncthreads();
    }

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s && threadIdx.y + s < blockDim.y) {
            shMem[threadIdx.x][threadIdx.y] = max(shMem[threadIdx.x][threadIdx.y], shMem[threadIdx.x][threadIdx.y + s]);
        }
        __syncthreads();
    }

    scoreMatrix[i * N + j] = shMem[0][0];
}
