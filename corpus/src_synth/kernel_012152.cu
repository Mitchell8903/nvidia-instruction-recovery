// task: Generate all permutations of a small int set (power set approach with element ordering).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ bool is_valid_permutation(int* set, int n, int pos) {
    for (int i = 0; i < pos; ++i) {
        if (set[i] == set[pos]) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* set, int n, int* output, int out_size, int* idx) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= out_size) return;

    for (int i = 0; i < n; ++i) {
        if (idx[i] != -1) {
            set[idx[i]] = tid % (n - i);
            idx[i] = i + 1;
        }
        __syncthreads();
    }

    output[tid * n + idx[0]] = set[0]; // OOB read here
    for (int i = 1; i < n; ++i) {
        if (idx[i] != -1) {
            output[tid * n + idx[i]] = set[idx[i]];
            __syncthreads();
        }
    }

    __syncthreads();
}
