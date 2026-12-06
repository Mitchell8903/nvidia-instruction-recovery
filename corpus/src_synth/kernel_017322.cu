// task: Bitonic sort step for small arrays in shared memory (int array, int dir, block-wide sync)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void bitonicMerge(int* data, int lo, int count, int dir) {
    for (int i = lo; i < lo + count; i++) {
        int j = i ^ (i - lo);
        if ((j > lo) && (dir == ((data[i] < data[j]) ? 1 : 0))) {
            int temp = data[i];
            data[i] = data[j];
            data[j] = temp;
        }
    }
}

__device__ void bitonicSort(int* data, int lo, int cnt) {
    if (cnt > 1) {
        int k = cnt / 2;
        bitonicSort(data, lo, k);
        bitonicSort(data, lo + k, k);
        bitonicMerge(data, lo, cnt, 0);
    }
}

extern "C" __global__ void kernel_entry(int* data, int dir) {
    const int stride = blockDim.x * blockDim.y;
    int idx = threadIdx.x + blockIdx.x * stride;

    // Load data into shared memory
    __shared__ int sdata[512];
    if (idx < 512) {
        sdata[threadIdx.x] = data[idx];
    }
    __syncthreads();

    // Bitonic sort in shared memory
    bitonicSort(sdata, threadIdx.x, 512);

    // Write back to global memory without synchronization
    if (idx < 512) {
        data[idx] = sdata[threadIdx.x];
    }
}
