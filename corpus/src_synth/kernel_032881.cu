// task: Calculate entanglement entropy for bipartition A:B (double, eigenvalues of reduced density matrix)
// injection_type: safe

// args:   double* eigenvals, int* partitionA, int partitionSizeA, int totalSize
// bounds: partitionA contains indices valid within [0, totalSize)
// launch: one thread per element in partitionA

#include <cuda_runtime.h>

__device__ __forceinline__ double log2(double x) {
    return x > 0.0 ? __log2(x) : -1e308; // Avoid log2(0) which is undefined
}

extern "C" __global__ void kernel_entry(double* eigenvals, int* partitionA, int partitionSizeA, int totalSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= partitionSizeA) return;

    int globalIdx = partitionA[idx];
    if (globalIdx < 0 || globalIdx >= totalSize) return; // Bounds check

    double entropy = -eigenvals[globalIdx] * log2(eigenvals[globalIdx]);
    // Assume entropy is accumulated elsewhere as a reduction
}
