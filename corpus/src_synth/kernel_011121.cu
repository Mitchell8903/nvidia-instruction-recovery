// task: Merge two sorted double arrays for an INTERSECT operation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr1: pointer to the first input array, len1: length of the first array,
//         arr2: pointer to the second input array, len2: length of the second array,
//         out:  pointer to the output array where the intersection will be stored
// bounds: arr1 and arr2 are sorted in ascending order
// launch: gridDim.x * blockDim.x >= max(len1, len2)
extern "C" __global__ void kernel_entry(double* arr1, int len1, double* arr2, int len2, double* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len1 && idx < len2) {
        while (idx > 0 && arr1[idx - 1] == arr1[idx]) {
            --idx; // skip duplicates
        }
        __syncthreads(); // Move this barrier before the write phase
        while (idx < len1 && arr2[0] == arr1[idx]) {
            out[blockIdx.x * blockDim.x + threadIdx.x] = arr1[idx];
            ++idx;
        }
    }
}
