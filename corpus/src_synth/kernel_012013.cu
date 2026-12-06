// task: Difference of two sorted float arrays (A \ B) with epsilon comparison.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - size of arrays
// bounds: A and B must be sorted, C can have any initial values, N > 0
// launch: Minimize registers, avoid branching in kernel
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N, float epsilon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float a_val = A[idx];
    bool found = false;

    for (int i = 0; i < N && !found; ++i) {
        if (fabs(B[i] - a_val) <= epsilon) {
            found = true;
        }
    }

    // Remove this __syncthreads()
    C[idx] = found ? 0.0f : a_val;
}
