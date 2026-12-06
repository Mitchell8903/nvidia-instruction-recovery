// task: Difference of two sorted int arrays (A \ B), outputting to a pre-allocated maximum size buffer.
// injection_type: safe

// args:   A: Pointer to first array; B: Pointer to second array; out: Output buffer; size_A: Size of first array; size_B: Size of second array; max_out_size: Maximum size of output buffer.
// bounds: 0 <= i < size_A, 0 <= j < size_B, 0 <= k < max_out_size
// launch: grid-stride loop with dynamic sharing

#include <cuda_runtime.h>

__device__ int safe_index(int* arr, int idx, int size) {
    return (idx >= 0 && idx < size) ? arr[idx] : INT_MAX;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* out, int size_A, int size_B, int max_out_size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= max_out_size) return;

    int i = 0, j = 0;
    while (i < size_A && j < size_B) {
        if (A[i] < B[j]) {
            out[tid] = A[i];
            __syncthreads();
            if (tid + blockDim.x > max_out_size - 1) break;
            tid += blockDim.x;
            i++;
        } else if (A[i] == B[j]) {
            __syncthreads();
            if (tid + blockDim.x > max_out_size - 1) break;
            tid += blockDim.x;
            i++;
            j++;
        } else {
            j++;
        }
    }

    while (i < size_A && tid < max_out_size) {
        out[tid] = A[i];
        __syncthreads();
        if (tid + blockDim.x > max_out_size - 1) break;
        tid += blockDim.x;
        i++;
    }
}
