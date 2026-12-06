// task: Deduplicate a sparse int set (remove duplicate indices).
// injection_type: waw_data_race

// args:   in_data: input array of integers, out_data: output array for deduplicated indices, size: number of elements in the input array
// bounds: size > 0
// launch: grid-stride loop; requires shared memory

#include <cuda_runtime.h>

__device__ void __inline__ swap(int* a, int* b) {
    int temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(const int* in_data, int* out_data, int size) {
    extern __shared__ int shared_mem[];

    int tid = threadIdx.x;
    int grid_size = blockDim.x * gridDim.x;

    if (tid >= size) return;

    int idx = tid;
    shared_mem[tid] = in_data[idx];

    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset && (idx + offset) < size) {
            if (shared_mem[tid] == shared_mem[tid + offset]) {
                out_data[idx] = -1; // Mark as duplicate
            }
        }
        __syncthreads();
    }

    __syncthreads();

    // Remove the guard to allow multiple threads to write
    for (int i = 0; i < size; ++i) {
        if (out_data[i] != -1) {
            out_data[i] = shared_mem[tid]; // Introduce WAW race here
        }
    }

    __syncthreads();

    int final_idx = blockIdx.x * blockDim.x + threadIdx.x;
    out_data[final_idx] = out_data[tid];
}
