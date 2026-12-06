// task: Search for first `float` element in `A` also present in sorted `B`
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array to search, B - sorted array of values to search against, N - size of A, M - size of B
// bounds: A and B are not empty, B is sorted in ascending order
// launch: 1 block with at least N threads

extern "C" __global__ void kernel_entry(float* A, float* B, int N, int M) {
    int idx = threadIdx.x;
    if (idx >= N) return;

    float target = A[idx];
    int low = 0, high = M - 1;

    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (B[mid] == target) {
            A[idx] = mid; // Store the index in A
            return;
        } else if (B[mid] < target) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    A[idx] = -1; // Target not found, store -1
}
