// task: Parallel scan (prefix sum) for stream compaction (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array of integers, output: output array of integers, predicate: compacting predicate, len: length of input and output arrays
// bounds: len > 0, input/output arrays are at least len elements long
// launch: grid-stride loop with blockDim.x = 256

__device__ int binary_search(int* data, int start, int end, int target) {
    while (start < end) {
        int mid = start + (end - start) / 2;
        if (data[mid] >= target)
            end = mid;
        else
            start = mid + 1;
    }
    return start;
}

__device__ void exclusive_scan(int* input, int* output, int len) {
    __shared__ int shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < len)
        shared[tid] = input[i];
    else
        shared[tid] = 0;
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        int index = tid + s;
        if (index < blockDim.x)
            shared[index] += shared[tid];
        __syncthreads();
    }

    output[i] = shared[tid];
}

extern "C" __global__ void kernel_entry(int* input, int* output, char* predicate, int len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len)
        return;

    if (predicate[i]) {
        int idx = binary_search(output, 0, i, input[i]);
        output[idx] = input[i]; // WAW race: multiple threads may write to the same 'idx'
    }
}
