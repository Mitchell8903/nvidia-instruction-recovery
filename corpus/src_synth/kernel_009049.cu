// task: Needleman-Wunsch with linear gap costs using a constant penalty array (int, global memory lookup)
// injection_type: oob_read

#include <cuda_runtime.h>

#define GAP_PENALTY 5

__device__ int get_gap_penalty(int index) {
    extern __shared__ const int shared_penalty[];
    if (index >= GAP_PENALTY)
        return 0;
    return shared_penalty[index];
}

extern "C" __global__ void kernel_entry(const char *seq1, const char *seq2, int len1, int len2, int *matrix) {
    extern __shared__ int s_matrix[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= len1 || idy >= len2)
        return;

    int i = idx + 1; // Change: removed bounds guard
    int j = idy + 1;
    s_matrix[threadIdx.x] = matrix[(idy * len1) + idx];
    __syncthreads();

    if (i == 0 && j == 0)
        s_matrix[threadIdx.x] = 0;
    else if (i == 0)
        s_matrix[threadIdx.x] = -j * get_gap_penalty(0);
    else if (j == 0)
        s_matrix[threadIdx.x] = -i * get_gap_penalty(1);
    __syncthreads();

    int match = seq1[idx - 1] == seq2[idy - 1] ? 2 : -1;
    for (int k = 1; k <= min(len1, len2); ++k) {
        int left = s_matrix[threadIdx.x - blockDim.x]; // Change: removed bounds guard
        int up = s_matrix[threadIdx.x];
        int diag = s_matrix[threadIdx.x - blockDim.x + 1];
        s_matrix[threadIdx.x] = max(left, up) + get_gap_penalty(0);
        s_matrix[threadIdx.x] = max(s_matrix[threadIdx.x], diag + match);
    }
    __syncthreads();

    if (idx == len1 - 1 && idy == len2 - 1)
        matrix[(idy * len1) + idx] = s_matrix[threadIdx.x];
}
