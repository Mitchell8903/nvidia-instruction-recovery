// task: Find `k`-th smallest element for `int` array using cooperative groups
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input int array, n - size of array, k - index of k-th smallest element (0-indexed)
// bounds: 1 <= n, 0 <= k < n
// launch: grid-stride loop; assumes power-of-two block size

__device__ int partition(int* arr, int left, int right) {
    int pivot = arr[right];
    int i = left - 1;
    for (int j = left; j < right; ++j) {
        if (arr[j] <= pivot) {
            ++i;
            int temp = arr[i];
            arr[i] = arr[j];
            arr[j] = temp;
        }
    }
    int temp = arr[i + 1];
    arr[i + 1] = arr[right]; // Out-of-bounds write here
    arr[right] = temp;
    return i + 1;
}

extern "C" __global__ void kernel_entry(int* arr, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    int left = 0;
    int right = n - 1;
    while (left < right) {
        int pivotIndex = partition(arr + idx, left, right);
        if (pivotIndex == k) break;
        else if (pivotIndex > k) right = pivotIndex - 1;
        else left = pivotIndex + 1;
    }

    __syncthreads();
}
