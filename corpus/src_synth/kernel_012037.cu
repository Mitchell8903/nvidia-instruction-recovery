// task: Symmetric difference of two unsorted int arrays (A Δ B) with shared memory presence arrays.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* out, int size) {
    extern __shared__ int sharedA[];
    extern __shared__ int sharedB[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        sharedA[threadIdx.x] = A[idx];
        sharedB[threadIdx.x] = B[idx];
    }
    __syncthreads();

    for (long long i = threadIdx.x; i <= size; i += blockDim.x) { // Out-of-bounds write here
        bool is_in_A = false;
        bool is_in_B = false;

        for (int j = 0; j < blockDim.x && sharedA[j] != -1; ++j) {
            if (sharedA[j] == i) {
                is_in_A = true;
                break;
            }
        }

        for (int j = 0; j < blockDim.x && sharedB[j] != -1; ++j) {
            if (sharedB[j] == i) {
                is_in_B = true;
                break;
            }
        }

        if ((is_in_A && !is_in_B) || (!is_in_A && is_in_B)) {
            out[idx] = i;
        } else {
            out[idx] = -1; // Indicator for no symmetric difference
        }
    }
}
