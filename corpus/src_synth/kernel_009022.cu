// task: Compute average sequence length for a batch of reads (float, global reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float reduce(float* data, int size) {
    extern __shared__ float sdata[];
    unsigned tid = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= size) return 0.0f;

    sdata[tid] = data[i];
    // Removed the missing __syncthreads() here

    for (unsigned s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid < 32) {
        volatile float* smem = sdata;
        for (int offset = 32; offset > 0; offset >>= 1) {
            smem[tid] += smem[tid + offset];
        }
    }

    return sdata[0] / size;
}

extern "C" __global__ void kernel_entry(float* reads, float* result, int num_reads) {
    unsigned tid = threadIdx.x;
    unsigned bid = blockIdx.x;
    unsigned n = blockDim.x * gridDim.x;

    float sum = 0.0f;
    for (unsigned i = bid; i < num_reads; i += n) {
        if (i < num_reads) sum += reads[i];
    }

    __shared__ float sdata[32];
    unsigned idx = threadIdx.x % 32;
    sdata[idx] = sum;

    // Removed the missing __syncthreads() here

    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) sdata[idx] += sdata[idx + s];
        __syncthreads();
    }

    if (idx == 0) result[blockIdx.x] = sdata[0];
}
