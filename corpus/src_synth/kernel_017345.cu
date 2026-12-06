// task: Merge sorted lists from shared memory to global memory (int shared_list_A,B, int global_output)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   shared_list_A: sorted list in shared memory A, shared_list_B: sorted list in shared memory B, global_output: output array in global memory
// bounds: shared_list_A and shared_list_B are already sorted and have the same length. global_output has enough space to hold all elements from both lists.
// launch: grid size of 1 block with threads equal to twice the length of the input lists

extern "C" __global__ void kernel_entry(int* shared_list_A, int* shared_list_B, int* global_output) {
    const int idx = threadIdx.x;
    const int len = blockDim.x / 2;

    // Load elements from shared memory
    __shared__ int s_A[128];
    __shared__ int s_B[128];
    if (idx < len) {
        s_A[idx] = shared_list_A[idx];
        s_B[idx] = shared_list_B[idx];
    }
    __syncthreads();

    // Merge sorted lists
    int i = 0, j = 0;
    for (int k = 0; k < len; ++k) {
        if (i == len || (j < len && s_A[i] > s_B[j])) {
            global_output[k] = s_B[j++]; // Vulnerable line
        } else {
            global_output[k] = s_A[i++];
        }
    }
}
