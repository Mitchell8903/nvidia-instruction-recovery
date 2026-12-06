// task: Evaluate overlap matrix elements using adaptive mesh refinement, single precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, B - output matrix, N - size of matrices
// bounds: 0 <= i, j < N
// launch: grid-stride loop, each thread computes one element of the output matrix

__device__ float adaptive_mesh_refinement(float a, float b) {
    // Example refinement function, replace with actual logic
    return a * b * (a + b);
}

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    // Compute matrix element (i, j)
    int i = static_cast<int>(idx / N);
    int j = static_cast<int>(idx % N);

    float result = adaptive_mesh_refinement(A[i * N + j], A[j * N + i + 1]); // OOB read here
    B[idx] = result;
}
