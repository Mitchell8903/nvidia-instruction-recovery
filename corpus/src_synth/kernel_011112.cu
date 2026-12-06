// task: Merge two sorted int32 arrays for a UNION ALL operation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, out - output array
// bounds: A and B must be sorted in ascending order, out must have enough space for both arrays
// launch: grid size = ceil((lenA + lenB) / blockDim.x), block size = blockDim.x

extern "C" __global__ void kernel_entry(int32_t* A, int32_t* B, int32_t* out, int32_t lenA, int32_t lenB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA + lenB) return;

    __shared__ int32_t s_A[256];
    __shared__ int32_t s_B[256];

    int i = idx / 2, j = idx / 2;
    if (idx % 2 == 0) {
        s_A[0] = i < lenA ? A[i] : INT_MAX;
        s_B[0] = j < lenB ? B[j] : INT_MAX;
    }
    __syncthreads();

    while (i < lenA || j < lenB) {
        if (s_A[0] <= s_B[0]) {
            out[idx] = s_A[0]; // WAW race here
            i++;
        } else {
            out[idx] = s_B[0]; // WAW race here
            j++;
        }
        idx++;
        if (idx >= lenA + lenB) break;
        __syncthreads();
        s_A[0] = i < lenA ? A[i] : INT_MAX;
        s_B[0] = j < lenB ? B[j] : INT_MAX;
        __syncthreads();
    }
}
