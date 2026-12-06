// task: Cartesian product of three int arrays (A x B x C) generating triples.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to first array
//         B - pointer to second array
//         C - pointer to third array
//         out - pointer to output array
// bounds: 0 <= i < sizeA, 0 <= j < sizeB, 0 <= k < sizeC
// launch: sizeA * sizeB * sizeC threads, one thread per triple

__device__ __forceinline__ int clamp(int x, int min_val, int max_val) {
    return (x < min_val) ? min_val : ((x > max_val) ? max_val : x);
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, const int* C, int* out, size_t sizeA, size_t sizeB, size_t sizeC) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeA * sizeB * sizeC) return;

    int i = clamp(idx / (sizeB * sizeC), 0, static_cast<int>(sizeA - 1));
    int j = clamp((idx / sizeC) % sizeB, 0, static_cast<int>(sizeB - 1));
    int k = clamp(idx % sizeC, 0, static_cast<int>(sizeC - 1));

    out[idx] = A[i] * B[j] * C[k];
}
