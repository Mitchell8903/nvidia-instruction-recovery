// task: Membership test for int, returning boolean and frequency.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int size, int target, bool* result, int* freq) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    __shared__ int shared_data[256];
    shared_data[threadIdx.x] = (tid < size) ? data[tid] : -1;
    __syncthreads();

    int local_freq = 0;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (shared_data[i] == target) {
            local_freq++;
        }
    }

    __shared__ int shared_freq[32];
    const int sidx = threadIdx.x / warpSize;
    shared_freq[sidx] = local_freq;
    __syncthreads();

    for (int i = sidx; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            shared_freq[threadIdx.x] += shared_freq[threadIdx.x + i];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *result = (shared_freq[0] > 0);
        *freq = shared_freq[0];
    }
}
