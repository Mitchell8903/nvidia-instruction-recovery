// task: Difference of two sorted float arrays (A \ B) using shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, out - output array, size - number of elements in each array
// bounds: A and B are sorted, out has enough space to store the result
// launch: grid-stride loop with dynamic shared memory allocation

__device__ void copy_if_not_present(float* A, float* B, float* out, int idxA, int idxB, int size) {
    if (idxA <= size && (idxB >= size || A[idxA] < B[idxB])) { // Out-of-bounds READ: change '<' to '<='
        out[idxA] = A[idxA];
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* out, int size) {
    extern __shared__ float shared_A[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        shared_A[threadIdx.x] = A[idx];
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            copy_if_not_present(shared_A, B, out, threadIdx.x * 2 + stride, threadIdx.x * 2, size);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && idx < size) {
        out[idx] = shared_A[0];
    }
}
