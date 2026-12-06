// task: Re-index global triangle IDs after compaction using CUB `inclusive_scan`
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_ids: [input triangle IDs], output_ids: [output triangle IDs], compact_size: [number of valid triangles]
// bounds: 0 <= input_ids[i] < max_triangle_id, 0 <= output_ids[i] < max_triangle_id, 0 <= i < input_size
// launch: gridDim.x * blockDim.x >= input_size

__device__ __forceinline__ void inclusive_scan(int* in, int* out, int size) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) shared[tid] = in[gid];
    else shared[tid] = 0; // Change from 'if (gid < size)' to 'else' to create an out-of-bounds read
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }

    if (gid < size) out[gid] = shared[tid];
}

extern "C" __global__ void kernel_entry(int* input_ids, int* output_ids, int compact_size) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < compact_size) {
        output_ids[gid] = input_ids[gid]; // Change 'input_ids[gid]' to 'input_ids[gid + 1]' to create an out-of-bounds read
    }
}
