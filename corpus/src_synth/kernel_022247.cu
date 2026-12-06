// task: Swap mutation on int8 chromosomes, using shared memory for temporary storage.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input chromosome, output: Output chromosome, size: Size of the chromosome
// bounds: input and output must be valid pointers, size > 0
// launch: 1D grid, 256 threads per block, sync after each swap

__device__ __forceinline__ void swap(int8_t* arr, int idx1, int idx2) {
    if (idx1 != idx2) {
        int8_t temp = arr[idx1];
        arr[idx1] = arr[idx2];
        arr[idx2] = temp;
    }
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, size_t size) {
    extern __shared__ int8_t sharedMem[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < size) {
        sharedMem[tid] = input[gid];
    }
    __syncthreads();

    // Perform swap mutation in shared memory
    if (tid < size - 1) {
        if (tid % 2 == 0) { // Introduce divergence here
            swap(sharedMem, tid, tid + 1);
        }
    }

    // Write back to global memory
    if (gid < size) {
        output[gid] = sharedMem[tid];
    }
}
