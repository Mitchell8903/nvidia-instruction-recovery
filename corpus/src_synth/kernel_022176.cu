// task: Perform selection based on a multi-criteria decision making process (float array).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr: input float array to select from, size: number of elements in arr
// bounds: 0 <= i < size for all valid indices
// launch: grid-stride loop, 1 block per element, 1 thread per element

__device__ int select_index(float* arr, int size) {
    extern __shared__ float s_arr[];
    int tid = threadIdx.x;
    s_arr[tid] = arr[tid];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && s_arr[tid] > s_arr[tid + stride]) {
            s_arr[tid] = s_arr[tid + stride]; // OOB read here
        }
        __syncthreads();
    }

    return tid;
}

extern "C" __global__ void kernel_entry(float* arr, int size, int* result) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    int selected_idx = select_index(arr + tid, size - tid);
    atomicMin(result, selected_idx + tid);
}
