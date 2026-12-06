// task: Search `int` array for unique elements, storing them compacted
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input int array; N - number of elements in A; B - output int array; M - size of B
// bounds: N > 0; M >= N
// launch: <<< N / blockDim.x + 1, blockDim.x >>>; grid-stride loop
extern "C" __global__ void kernel_entry(int* A, int N, int* B, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int value = A[idx];
    bool is_unique = true;
    for (long long i = 0; i < idx; ++i) {
        if (A[i] == value) {
            is_unique = false;
            break;
        }
    }

    // Injected WAR race: Remove __syncthreads() to create a data race
    // if (is_unique && idx < M) B[idx] = value;

    if (is_unique && idx < M) {
        B[idx] = value;  // Move the write after the read without synchronization
    }
}
