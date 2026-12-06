// task: Difference of two int arrays (A \ B), storing elements and source (A).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array 1
//         B - input array 2
//         C - output array (difference)
//         D - output array (source, A or B)
// bounds: A and B have the same size, C and D have the same size
// launch: grid-stride loop, each thread handles one element

__device__ int safe_fetch(int* arr, long long idx) {
    if (idx >= 0 && idx < blockDim.x * gridDim.x) return arr[idx];
    return -1; // or handle out-of-bounds as needed
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int* D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    int a_val = safe_fetch(A, idx);
    int b_val = safe_fetch(B, idx);

    if (a_val != -1 && b_val != -1) {
        if (a_val == b_val) {
            C[idx] = 0;
            D[idx] = -1; // Indicates neither A nor B
        } else if (a_val > b_val) {
            C[idx] = a_val - b_val;
            D[idx] = 0; // Indicates A
        } else {
            C[idx] = b_val - a_val;
            D[idx] = 1; // Indicates B
        }
    } else {
        C[idx] = -1; // Out of bounds or invalid value
        D[idx] = -1;
    }

    __syncthreads();
}
