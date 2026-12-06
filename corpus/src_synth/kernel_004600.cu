// task: Sort `double` array by thread block using a local Bitonic sort
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: double array to sort, n: size of the array
// bounds: n is a power of 2
// launch: 1D grid with number of blocks equal to half of the number of threads per block

extern "C" __global__ void kernel_entry(double* data, int n) {
    __shared__ double sdata[512];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0; // Initialize unused elements
    }
    // Removed __syncthreads() here to introduce WAR race

    int stride = 1;
    while (stride <= n / 2) {
        int ixj = tid ^ stride;
        if (ixj > tid) {
            if ((tid & stride) == 0 && sdata[tid] > sdata[ixj]) {
                double tmp = sdata[tid];
                sdata[tid] = sdata[ixj];
                sdata[ixj] = tmp;
            }
        } else {
            if ((tid & stride) != 0 && sdata[tid] < sdata[ixj]) {
                double tmp = sdata[tid];
                sdata[tid] = sdata[ixj];
                sdata[ixj] = tmp;
            }
        }
        __syncthreads(); // Added back here to ensure proper synchronization after write
        stride *= 2;
    }

    // Write back to global memory
    if (i < n) {
        data[i] = sdata[tid];
    }
}
