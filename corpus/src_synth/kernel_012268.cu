// task: Union of two sorted int arrays using a merge-join style algorithm.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr1 and arr2 are sorted input arrays; out is the output array
// bounds: arr1 and arr2 have at least min_size elements, 0 <= min_size <= max_size
// launch: grid-stride loop over the maximum of arr1's and arr2's sizes

extern "C" __global__ void kernel_entry(int* arr1, int* arr2, int* out, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    __shared__ int s_arr1[512];
    __shared__ int s_arr2[512];

    int s_idx1 = threadIdx.x;
    int s_idx2 = threadIdx.x;
    s_arr1[s_idx1] = INT_MAX; // Initialize to infinity
    s_arr2[s_idx2] = INT_MAX;

    if (index < size) {
        s_arr1[s_idx1] = arr1[index];
    }
    // Removed the __syncthreads() here

    int result = INT_MAX;
    while (s_arr1[s_idx1] != INT_MAX && s_arr2[s_idx2] != INT_MAX) {
        if (s_arr1[s_idx1] <= s_arr2[s_idx2]) {
            result = s_arr1[s_idx1];
            s_idx1++;
        } else {
            result = s_arr2[s_idx2];
            s_idx2++;
        }
        __syncthreads();
        out[index] = result;
        __syncthreads();
    }

    if (s_idx1 < 512 && s_arr1[s_idx1] != INT_MAX) {
        out[index] = s_arr1[s_idx1];
    } else if (s_idx2 < 512 && s_arr2[s_idx2] != INT_MAX) {
        out[index] = s_arr2[s_idx2];
    }
}
