// task: Generate order picking lists using cooperative_groups (int, block-level sort by location).
// injection_type: safe

#include <cuda_runtime.h>
#include <cooperative_groups.h>

using namespace cooperative_groups;

// args:   items[] - input items to be sorted by their locations
// bounds: items[] is of size gridDim.x * blockDim.x
// launch: 1D block-based sorting, each block sorts a segment of the array

extern "C" __global__ void kernel_entry(int* items, int numItems) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    extern __shared__ int s_items[];
    if (gid < numItems) {
        s_items[tid] = items[gid];
    }
    __syncthreads();

    // Perform block-level sort using parallel prefix sum
    int n = blockDim.x;
    while (n > 1) {
        int step = n / 2;
        if (tid < step) {
            s_items[tid] += s_items[tid + step];
        }
        __syncthreads();
        n = step;
    }

    // Perform block-level sort using parallel prefix max
    int maxVal = s_items[blockDim.x - 1];
    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (tid < i) {
            maxVal = max(maxVal, s_items[tid + i]);
        }
        __syncthreads();
    }

    // Adjust shared memory values to be sorted by location
    for (int i = blockDim.x - 1; i > 0; --i) {
        if (tid < i && s_items[tid] >= maxVal) {
            int temp = s_items[tid];
            s_items[tid] = s_items[i];
            s_items[i] = temp;
        }
        __syncthreads();
    }

    // Write back sorted data to global memory
    if (gid < numItems) {
        items[gid] = s_items[tid];
    }
}
