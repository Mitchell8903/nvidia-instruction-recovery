// task: Search `int` array for the `k`-th occurrence of a target value
// injection_type: safe

#include <cuda_runtime.h>

// args:   int* arr - input array to search, int n - size of array, int k - k-th occurrence to find, int target - value to search for, int* result - output pointer for index or -1 if not found
// bounds: 0 <= n <= 2^31-1, 0 <= k <= min(n, 2^31-1), valid pointers for arr and result
// launch: min(1, (n+255)/256) blocks with at least min(1, n/256) threads per block

__device__ int search(int* arr, int n, int k, int target) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return -1;

    __shared__ int found[256];
    found[threadIdx.x] = 0;
    __syncthreads();

    if (arr[tid] == target) {
        atomicAdd(&found[0], 1);
    }
    __syncthreads();

    int count = found[0];
    if (count < k) return -1;

    int index = tid;
    for (int i = 1; i < k; ++i) {
        while (arr[index] != target || atomicCAS(&found[i], 0, 1) == 0) {
            index++;
        }
    }

    return index;
}

extern "C" __global__ void kernel_entry(int* arr, int n, int k, int target, int* result) {
    *result = search(arr, n, k, target);
}
