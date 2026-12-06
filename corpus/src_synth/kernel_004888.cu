// task: Binary search `float` array where each thread handles a single search query on a global array
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr (input array to search), key (search queries), result (output results)
// bounds: arr_size > 0, key_count > 0
// launch: gridDim.x * blockDim.x >= key_count

__device__ int binary_search(const float* arr, int start, int end, float key) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (arr[mid] == key)
            return mid;
        else if (arr[mid] < key)
            start = mid + 1;
        else
            end = mid - 1;
    }
    return -1; // Not found
}

extern "C" __global__ void kernel_entry(const float* arr, int arr_size, const float* keys, int key_count, int* results) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= key_count)
        return;

    int result_index = tid;
    float key = keys[tid];
    // Introduce raw_data_race by removing the __syncthreads() after the write to results[result_index]
    int result = binary_search(arr, 0, arr_size - 1, key);
    results[result_index] = result; // Race here
}
