// task: Quick sort for long long integers using a fixed pivot at beginning of partition
// injection_type: raw_data_race

// args:   A - array to sort, N - number of elements in array
// bounds: N > 0
// launch: grid-stride loop with linear partitioning

#include <cuda_runtime.h>

__device__ void swap(long long* arr, int i, int j) {
    if (i != j) {
        long long temp = arr[i];
        arr[i] = arr[j];
        arr[j] = temp;
    }
}

extern "C" __global__ void kernel_entry(long long* A, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Fixed pivot at the beginning
    const long long pivot = A[0];

    if (A[idx] < pivot) {
        // Find first element greater than or equal to pivot from right
        for (int j = idx + 1; j < N; ++j) {
            __syncthreads(); // Removed
            if (A[j] >= pivot) {
                swap(A, idx, j);
                break;
            }
        }
    }
}
