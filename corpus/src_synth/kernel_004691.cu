// task: Sort `int` array, then filter elements > threshold (fused sort-filter)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data (input int array), out_data (output int array), threshold (int), N (number of elements)
// bounds: 0 <= index < N for all accesses
// launch: kernel will be launched with at least one block, each block size will fit within shared memory limits

__device__ __forceinline__
void swap(int& a, int& b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int* in_data, int* out_data, int threshold, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Load data into shared memory
    extern __shared__ int shared_data[];
    shared_data[threadIdx.x] = in_data[idx];
    __syncthreads();

    // Sort the element in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            swap(shared_data[threadIdx.x], shared_data[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    // Filter elements greater than threshold
    if (shared_data[1] > threshold) { // Out-of-bounds read here
        out_data[idx] = shared_data[1];
    } else {
        out_data[idx] = 0;
    }
}
