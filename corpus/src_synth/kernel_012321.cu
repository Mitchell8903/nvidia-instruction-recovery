// task: Union of two sorted int arrays, handling negative numbers.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void copy_and_advance(int* arr, int size, int* out, long long* index) {
    if (*index <= size) {  // Out-of-bounds READ: change "<" to "<="
        out[(*index)] = arr[*index];
        (*index)++;
    }
}

extern "C" __global__ void kernel_entry(const int* arr1, int n1, const int* arr2, int n2, int* out, long long out_size) {
    long long index1 = blockIdx.x * blockDim.x + threadIdx.x;
    long long index2 = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ int s_arr1[512];
    __shared__ int s_arr2[512];

    // Initialize shared memory
    if (index1 < n1) {
        s_arr1[threadIdx.x] = arr1[index1];
    } else {
        s_arr1[threadIdx.x] = INT_MAX;
    }
    if (index2 < n2) {
        s_arr2[threadIdx.x] = arr2[index2];
    } else {
        s_arr2[threadIdx.x] = INT_MAX;
    }
    __syncthreads();

    long long out_index = blockIdx.z * blockDim.z + threadIdx.z;

    while (out_index < out_size) {
        if (s_arr1[0] <= s_arr2[0]) {
            copy_and_advance(s_arr1, n1, out, &out_index);
        } else {
            copy_and_advance(s_arr2, n2, out, &out_index);
        }
        __syncthreads();
    }
}
