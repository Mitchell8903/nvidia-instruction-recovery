// task: Sample sort for large arrays of integers (multi-phase)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* d_input, int* d_output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = blockDim.x * gridDim.x;

    // Phase 1: Load data into shared memory
    __shared__ int s_data[256];
    int index = bid * blockDim.x + tid;
    if (index < n) {
        s_data[tid] = d_input[index];
    } else {
        s_data[tid] = INT_MAX; // Sentinel value for out-of-bounds indices
    }
    __syncthreads();

    // Phase 2: Sample sort in shared memory
    int temp;
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid + stride < blockDim.x) { // Introduce divergence here
            if (s_data[tid] > s_data[tid + stride]) {
                temp = s_data[tid];
                s_data[tid] = s_data[tid + stride];
                s_data[tid + stride] = temp;
            }
        }
        __syncthreads();
    }

    // Phase 3: Write sorted data back to global memory
    if (index < n) {
        d_output[index] = s_data[tid];
    }
}
