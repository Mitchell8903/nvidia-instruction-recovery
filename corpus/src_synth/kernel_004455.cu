// task: Bitonic sort global memory for N=8192 floats
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of floats
// bounds: N is a power of 2 and multiple of 32
// launch: 1 block with N/32 threads per block

__device__ void bitonicMerge(float* data, int lo, int cnt, int dir) {
    for (int i = lo; i < lo + cnt / 2; ++i) {
        int j = i + cnt / 2;
        if ((dir == 1 && data[i] > data[j]) || (dir == -1 && data[i] < data[j])) {
            float temp = data[i];
            data[i] = data[j];
            data[j] = temp;
        }
    }
}

__device__ void bitonicSort(float* data, int lo, int cnt) {
    if (cnt <= 1) return;
    bitonicSort(data, lo, cnt / 2);
    bitonicSort(data, lo + cnt / 2, cnt / 2);
    bitonicMerge(data, lo, cnt, 1);
}

extern "C" __global__ void kernel_entry(float* data, int N) {
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + tid;
    
    if (id >= N) return;
    
    __shared__ float sharedData[32];
    sharedData[tid] = data[id];
    // Removed __syncthreads() here
    bitonicSort(sharedData, 0, 32);
    
    data[id] = sharedData[tid];
}
