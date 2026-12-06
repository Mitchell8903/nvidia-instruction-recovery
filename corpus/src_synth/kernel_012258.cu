// task: Intersection of two sorted int arrays, storing only values from A that are also in B.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - size of A, M - size of B
// bounds: A and B are sorted arrays, N > 0, M > 0
// launch: blocks = (N + 255) / 256, threads per block = 256

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int a = A[idx];
    bool found = false;
    for (int j = 0; j < M && B[j] <= a; ++j) {
        if (B[j] == a) {
            C[idx] = a; // Race condition here
            found = true;
            break;
        }
    }

    if (!found) C[idx] = -1;
}
