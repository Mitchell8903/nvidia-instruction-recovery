// task: Sum of absolute differences (SAD) for a patch (uint8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input image, B: reference patch, patchSize: size of the patch, result: output SAD
// bounds: A and B are at least patchSize x patchSize in size
// launch: grid-stride loop over A with block size 16x16

__device__ unsigned int abs_diff(unsigned char a, unsigned char b) {
    return (a > b) ? a - b : b - a;
}

extern "C" __global__ void kernel_entry(const unsigned char* A, const unsigned char* B, int patchSize, unsigned int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= patchSize * patchSize) return;

    unsigned int sad = 0;
    for (int i = 0; i < patchSize; ++i) {
        unsigned int rowA = idx / patchSize + i;
        unsigned int colA = idx % patchSize;
        unsigned int rowB = i;
        unsigned int colB = 0;

        sad += abs_diff(A[rowA * patchSize + colA], B[rowB * patchSize + colB]); // OOB write occurs here
    }

    __shared__ unsigned int shared_sad[16];
    int tid = threadIdx.x;
    shared_sad[tid] = sad;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sad[tid] += shared_sad[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, shared_sad[0]);
    }
}
