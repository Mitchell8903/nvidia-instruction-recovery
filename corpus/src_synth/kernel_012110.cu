// task: Check if an `unsigned int` is a member of a sorted `unsigned int` array.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array, N - number of elements in A, x - value to search for
// bounds: A must be sorted in ascending order
// launch: Grid-stride loop; block size should divide N evenly
extern "C" __global__ void kernel_entry(unsigned int* A, unsigned int N, unsigned int x) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Binary search for the element in the sorted array
    unsigned int left = 0;
    unsigned int right = N - 1;
    while (left <= right) {
        unsigned int mid = (left + right) / 2;
        if (A[mid] == x) {
            A[0] = 1; // Mark found
            __syncthreads();
            return;
        } else if (A[mid] < x) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    // Mark not found
    A[0] = 0;
    __syncthreads();
}
