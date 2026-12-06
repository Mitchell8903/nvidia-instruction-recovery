// task: Deduplicate an int array, outputting unique elements and their frequency.
// injection_type: raw_data_race

// args:   input: Input int array; size: Size of the input array; output: Output buffer for unique elements and their frequency; out_size: Pointer to store the number of unique elements
// bounds: input is a valid pointer to an int array of size size; output is a valid pointer to an int array with enough space to hold at most size/2 elements (each element and its count)
// launch: gridDim.x * blockDim.x >= size

#include <cuda_runtime.h>

__device__ int binary_search(int* arr, int left, int right, int target) {
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) return mid;
        else if (arr[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* input, int size, int* output, int* out_size) {
    __shared__ int shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) shared[tid] = input[i];
    else shared[tid] = 0; // Initialize unused elements to avoid undefined behavior
    // __syncthreads(); // Removed to introduce the race

    int unique_count = 0;
    for (int j = tid; j < size; j += blockDim.x * gridDim.x) {
        if (j == 0 || input[j] != input[j - 1]) {
            int pos = binary_search(output, 0, unique_count * 2 - 1, input[j]);
            if (pos == -1) {
                output[unique_count * 2] = input[j];
                output[unique_count * 2 + 1] = 1;
                unique_count++;
            } else {
                atomicAdd(&output[pos * 2 + 1], 1);
            }
        }
    }

    __syncthreads();
    if (tid == 0) *out_size = unique_count;
}
