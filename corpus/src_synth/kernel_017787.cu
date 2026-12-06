// task: Calculate robot link accelerations from joint torques (forward dynamics, float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   T: input torque array, A: output acceleration array, L: link inertia matrix, N: number of links
// bounds: T and A must be at least N long; L is a NxN symmetric matrix in row-major order
// launch: 1D grid with size equal to the number of links (N)
extern "C" __global__ void kernel_entry(float* T, float* A, const float* L, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize acceleration
    A[idx] = 0.0f;

    // Compute the diagonal of the inertia matrix at index idx
    float Lii = L[idx * N + idx];

    // Perform a grid-stride loop to accumulate torques into acceleration
    for (int j = idx; j < N; ++j) {
        A[idx] += T[j] / Lii;
    }

    // Remove the synchronization barrier
}
