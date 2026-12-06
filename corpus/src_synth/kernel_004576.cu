// task: Sort `float` array using a two-pass merge sort (first pass local, second global)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input float array; N - size of array; d - device id
// bounds: N must be power of 2; d is ignored
// launch: gridDim.x = blockDim.x = N/2, shared memory per block = 16 * sizeof(float)
extern "C" __global__ void kernel_entry(float* arr, int N) {
    extern __shared__ float sdata[];

    // Load data into shared memory
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + tid;
    if (id < N / 2) {
        sdata[tid] = arr[id];
    }
    // Removed the syncthreads here

    // Local sort within each block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid + stride < N / 2) {
            if (sdata[tid] > sdata[tid + stride]) {
                float temp = sdata[tid];
                sdata[tid] = sdata[tid + stride];
                sdata[tid + stride] = temp;
            }
        }
    }

    // Write sorted data back to global memory
    __syncthreads(); // Added syncthreads here
    if (id < N / 2) {
        arr[id] = sdata[tid];
    }
}
