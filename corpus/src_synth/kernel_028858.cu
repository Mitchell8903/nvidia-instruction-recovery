// task: Raster index of maximum value (int, reduction with atomic CAS)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width) {
    __shared__ int shared_max;
    int tid = threadIdx.x;

    // Load data into shared memory
    if (tid < width) {
        shared_max = input[tid];
    }
    // Removed __syncthreads() here

    // Perform reduction in shared memory
    for (int s = width / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max = max(shared_max, shared_max + s);
        }
        __syncthreads();
    }

    // Write result to global memory from thread 0
    if (tid == 0) {
        output[0] = shared_max;
    }
}
