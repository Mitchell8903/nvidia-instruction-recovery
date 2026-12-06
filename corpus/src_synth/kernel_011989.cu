// task: Intersection of two sorted float arrays, using texture memory for one input.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TEXTURE_WIDTH 1024

// args:   A - Pointer to the first sorted float array (device)
//         B - Pointer to the second sorted float array (device)
//         C - Output buffer for intersection result (device)
//         lenA - Length of the first array
//         lenB - Length of the second array
// bounds: Both arrays are sorted and unique
// launch: Grid-stride loop with shared memory

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int lenA, int lenB) {
    extern __shared__ float sharedA[];
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = 0;
    int k = 0;
    int idxC = 0;

    // Load elements from A into shared memory
    if (i < lenA && threadIdx.x == 0) {
        sharedA[threadIdx.x] = A[i];
    }
    __syncthreads();

    while (j < lenB && k < blockDim.x) {
        float a = sharedA[k];
        float b = B[j];

        if (a < b) {
            i += blockDim.x;
            if (i < lenA) {
                sharedA[k] = A[i];
                __syncthreads();
                k++;
            } else {
                break;
            }
        } else if (a > b) {
            j++;
        } else {
            C[idxC++] = a;
            i += blockDim.x;
            if (i < lenA && threadIdx.x == 0) { // Divergent barrier
                sharedA[k] = A[i];
                __syncthreads();
                k++;
            } else {
                break;
            }
            j++;
        }
    }
}
