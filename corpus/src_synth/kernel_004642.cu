// task: Sort `float` array using a segmented Merge sort on block-level segments
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output array to be sorted
// bounds: data size must be a multiple of block size (N)
// launch: 1D grid with N blocks and 1 thread per block

extern "C" __global__ void kernel_entry(float* data, int N) {
    extern __shared__ float sdata[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < N) {
        sdata[tid] = data[bid * N + tid];
    }
    
    // Move the synchronization barrier here to introduce the race
    __syncthreads();

    // Perform merge sort on the shared memory segment
    for (int stride = 1; stride < N; stride *= 2) {
        int idx = 2 * stride * tid;
        if (idx < N) {
            if (tid % (2 * stride) == stride - 1) {
                if (sdata[idx] > sdata[idx + stride]) {
                    float temp = sdata[idx];
                    sdata[idx] = sdata[idx + stride];
                    sdata[idx + stride] = temp;
                }
            }
        }
    }

    // Write the sorted segment back to global memory
    if (tid < N) {
        data[bid * N + tid] = sdata[tid];
    }
}
