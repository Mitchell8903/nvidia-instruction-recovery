// task: Compute INTERSECT of two char[N] arrays using hash tables.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a: pointer to first char array, b: pointer to second char array, N: size of arrays
// bounds: 0 <= a[i], b[i] < 256 for all i in [0, N)
// launch: gridSize * blockSize >= N

extern "C" __global__ void kernel_entry(const char* a, const char* b, int N) {
    __shared__ unsigned int hashA[256];
    __shared__ unsigned int hashB[256];

    // Initialize shared memory
    int tid = threadIdx.x;
    if (tid < 256) {
        hashA[tid] = 0;
        hashB[tid] = 0;
    }
    __syncthreads();

    // Fill hash tables
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        hashA[a[idx]]++;
        hashB[b[idx]]++;
    }
    __syncthreads();

    // Compute intersection
    for (int i = 0; i <= 256; ++i) { // Injection: change "<" to "<="
        int countA = hashA[i];
        int countB = hashB[i];
        if (countA > 0 && countB > 0) {
            // Output intersecting elements (for simplicity, assume output buffer is large enough)
            __shared__ char result[256];
            int resIdx = atomicAdd((int*)&result[0], 1);
            result[resIdx] = i; // Injection: change "i" to "i + 1"
        }
    }
}
