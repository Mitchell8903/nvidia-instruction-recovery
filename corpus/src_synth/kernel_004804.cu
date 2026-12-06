// task: Linear search `int` array to count occurrences
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input int array; N - size of the array; target - int to search for
// bounds: N > 0, arr is valid for [0, N-1]
// launch: 1 block with N threads

__device__ int countOccurrences(int* arr, int N, int target) {
    int occurrences = 0;
    if (threadIdx.x < N) {
        if (arr[threadIdx.x] == target) {
            occurrences = 1;
        }
    }
    __syncthreads(); // Introduce barrier divergence
    return occurrences;
}

extern "C" __global__ void kernel_entry(int* arr, int N, int target, int* result) {
    *result = countOccurrences(arr, N, target);
}
