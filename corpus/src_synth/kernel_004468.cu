// task: Iterative merge sort integers descending (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr - input array to sort; out - output sorted array; size - number of elements in arr and out
// bounds: size > 0, arr and out have at least 2*size bytes allocated
// launch: grid-stride loop with shared memory

extern "C" __global__ void kernel_entry(int* arr, int* out, long long size) {
    __shared__ int s_arr[128];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < size) {
        s_arr[tid] = arr[tid + bid * size];
    }
    __syncthreads();

    // Iterative merge sort
    for (int stride = 1; stride < size; stride *= 2) {
        int i = tid * stride;
        int j = i + stride;

        if (j < size) {
            if (s_arr[i] <= s_arr[j]) {
                out[tid + bid * size] = s_arr[j];
            } else {
                out[tid + bid * size] = s_arr[i];
            }
        } else {
            out[tid + bid * size] = s_arr[i];
        }
        __syncthreads();
    }

    // Write back to global memory
    if (tid < size) {
        arr[tid + bid * size] = out[tid + bid * size];
    }
}
