// task: Count matching positions between two packed DNA sequences (int, `__popc` on AND)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seq1: first packed DNA sequence (int)
//         seq2: second packed DNA sequence (int)
// bounds: seq1 and seq2 have the same length, at least 32 elements
// launch: grid-stride loop with block size of 256 threads

__device__ int popc_and(int a, int b) {
    return __popc(a & b);
}

extern "C" __global__ void kernel_entry(const int* seq1, const int* seq2, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 32) {
        // Removed __syncthreads()
        atomicAdd(result, popc_and(seq1[idx], seq2[idx]));
    }
}
