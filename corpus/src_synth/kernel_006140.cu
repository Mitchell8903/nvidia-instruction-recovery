// task: Batched computation of the trace of an element in GF(p^k).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: Pointer to the input matrix
//         p:    Prime number p
//         k:    Power of the prime k
//         N:    Number of elements in the batch
// bounds: data is a pointer to an array of N matrices, each of size p^k x p^k
// launch: gridDim.x * blockDim.x must be greater than or equal to N

extern "C" __global__ void kernel_entry(int* data, int p, int k, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const int size = p * k;
    const int matrixIdx = idx * size * size;
    int trace = 0;

    for (int i = 0; i < size; ++i) {
        const long long elementIdx = matrixIdx + i * size + i;
        if (elementIdx >= N * size * size) break;
        trace += data[elementIdx];
    }

    // Write the result back to global memory
    data[N * size * size + idx] = trace;  // Out-of-bounds write: idx + N * size * size instead of idx
}
