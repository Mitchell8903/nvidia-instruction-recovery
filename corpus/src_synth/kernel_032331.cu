// task: Estimate lead time for finished goods (float, sum of processing times, critical path).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *processing_times - array of processing times for each task
//        int   num_tasks         - number of tasks
// bounds: num_tasks > 0
// launch: grid-stride loop, 1D block

__device__ float sum_reduce(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float *processing_times, int num_tasks, float *result) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_tasks) {
        return;
    }

    // Load data into shared memory
    sdata[tid] = processing_times[i];
    __syncthreads();

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = sum_reduce(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
