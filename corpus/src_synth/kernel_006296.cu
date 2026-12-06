// task: Perform a single sweep of the Gauss-Seidel method for a 3D grid (float, cache-aware access pattern)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input 3D grid, B: output 3D grid, N: dimension of each axis
// bounds: A and B must be at least N x N x N in size
// launch: N x N x N threads
extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= N || idy >= N || idz >= N) return;

    float sum = 0.0f;
    int count = 0;

    // Check neighbors and accumulate
    if (idz > 0) {
        sum += A[(idz - 1) * N * N + idx * N + idy];
        count++;
    }
    if (idz < N - 1) {
        sum += A[(idz + 1) * N * N + idx * N + idy];
        count++;
    }
    if (idy > 0) {
        sum += A[idz * N * N + (idx * N + idy - 1)];
        count++;
    }
    if (idy < N - 1) {
        sum += A[idz * N * N + (idx * N + idy + 1)];
        count++;
    }
    if (idx > 0) {
        sum += A[idz * N * N + ((idx - 1) * N + idy)];
        count++;
    }
    if (idx < N - 1) {
        sum += A[idz * N * N + ((idx + 1) * N + idy)];
        count++;
    }

    B[idx * N * N + idy * N + idz] = sum / static_cast<float>(count);
}
