// task: Sparse dot product of two sparse vectors (COO, float, sum(A[i]*B[i]))
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val: array of non-zero values from vector A
//         A_ind: array of indices corresponding to non-zero values in A
//         B_val: array of non-zero values from vector B
//         B_ind: array of indices corresponding to non-zero values in B
//         nA:    number of non-zero elements in vector A
//         nB:    number of non-zero elements in vector B
//         n:     total size of vectors A and B
// bounds: 0 <= A_ind[i] < n, 0 <= B_ind[i] < n for all i
// launch: (nA + 255) / 256

__device__ float dot_product(float* A_val, int* A_ind, float* B_val, int* B_ind, int nA, int nB, int n) {
    extern __shared__ float s_dot[];
    float partial_sum = 0.0f;
    
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < nA && A_ind[idx] < n) {
        for (int i = 0; i < nB; ++i) {
            if (B_ind[i] == A_ind[idx]) {
                partial_sum += A_val[idx] * B_val[i];
                break;
            }
        }
    }
    
    s_dot[threadIdx.x] = partial_sum;
    // Removed the __syncthreads() here to introduce WAR race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
        }
        // Added a misplaced __syncthreads() here to hide the race
        __syncthreads();
    }
    
    return threadIdx.x == 0 ? s_dot[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_ind, float* B_val, int* B_ind, int nA, int nB, int n, float* result) {
    *result = dot_product(A_val, A_ind, B_val, B_ind, nA, nB, n);
}
