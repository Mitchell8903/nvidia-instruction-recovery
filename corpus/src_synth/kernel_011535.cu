// task: Reduction to find the max value and second max value in a 1D float array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input array, n - number of elements
// bounds: arr is not null, n > 0
// launch: grid-stride loop with block size <= 512

extern "C" __global__ void kernel_entry(float* arr, float* max_val, float* second_max_val, int n) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = -INFINITY;
    }
    __syncthreads();

    // Perform reduction to find max and second max
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float tmp = fmaxf(sdata[tid], sdata[tid + s]);
            sdata[tid] = (tmp == sdata[tid]) ? sdata[tid + s] : sdata[tid];
        }
    }

    // Write max and second max to global memory
    if (tid == 0) {
        float local_max = sdata[0];
        for (unsigned int j = blockDim.x; j < n; j += blockDim.x) {
            float val = arr[j + tid]; // Swap order of read and write
            if (val > local_max) {
                if (local_max != -INFINITY) {
                    *second_max_val = local_max;
                }
                local_max = val;
            } else if (val > *second_max_val && val != local_max) {
                *second_max_val = val;
            }
        }
        *max_val = local_max;
    }
}
