// task: Sort `float` array using an optimized block-local merge sort with shared memory and cooperative groups
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* arr - input/output array to be sorted, int size - number of elements in the array
// bounds: size > 0
// launch: block.x >= log2(size), grid.x * block.x * sizeof(float) <= shared memory

extern "C" __global__ void kernel_entry(float* arr, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    __shared__ float sdata[256];

    // Load data into shared memory
    if (tid < size) {
        sdata[tid] = arr[bid * bsz + tid];
    }
    __syncthreads();

    // Block-local merge sort
    for (int s = 1; s < bsz; s *= 2) {
        int i = tid;
        while (i < bsz) {
            if (i + s < bsz) {
                float tmp = sdata[i + s];
                if (sdata[i] > tmp) {
                    sdata[i + s] = sdata[i];
                    sdata[i] = tmp;
                }
            }
            i += 2 * s;
        }
    }
    __syncthreads(); // Removed barrier

    // Write sorted data back to global memory
    if (tid < size) {
        arr[bid * bsz + tid] = sdata[tid];
    }
}
