// task: Select K-th smallest element from an array of floats (quickselect-like)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array, k - index of the K-th smallest element to find
// bounds: arr is not null, 0 <= k < length(arr)
// launch: at least one block with enough threads for each element in arr

__device__ float select_kth_smallest(float* arr, int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) return arr[idx];
    __syncthreads();
    float pivot = arr[0];
    int i = -1, j = 1;
    while (j < k) {
        if (arr[j] < pivot) {
            i++;
            float temp = arr[i];
            arr[i] = arr[j];
            arr[j] = temp;
        }
        j++;
    }
    return arr[i + 1]; // Shifted by +1
}

extern "C" __global__ void kernel_entry(float* arr, int k, float* result) {
    *result = select_kth_smallest(arr + blockIdx.x * blockDim.x, k);
}
