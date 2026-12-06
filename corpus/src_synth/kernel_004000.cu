// task: Triangle counting for specific types of triangles (int count)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input adjacency matrix, B - output triangle count, n - number of vertices
// bounds: 0 <= A[i][j] <= 1 for all i, j; B[0] is the output count; n > 0
// launch: blockIdx.x * blockDim.x < n * (n - 1) / 2

__device__ __forceinline__ int min3(int a, int b, int c) {
    return min(a, min(b, c));
}

extern "C" __global__ void kernel_entry(const char* A, short* B, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * (n - 1) / 2) return;

    int i = idx / (n - 1);
    int j = idx % (n - 1) + i + 1;

    // OOB READ: Shift the read index by +1
    if (j == n) return;

    int count = A[i] & A[j];
    for (int k = 0; k < i; ++k) {
        if ((A[i] & A[k]) && (A[j] & A[k])) {
            // OOB READ: Shift the read index by +1
            count += A[k];
        }
    }

    __syncthreads();

    if (idx == 0) {
        B[0] = count;
    }
}
