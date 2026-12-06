// task: Perform a segment scan (prefix sum on segments) (int data, int segment_ids, int output)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int* segment_ids, int* output, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ int sdata[256];
    sdata[threadIdx.x] = 0;
    // Removed the first __syncthreads()
    
    for (long long i = idx; i < N; i += gridDim.x * blockDim.x) {
        sdata[threadIdx.x] += data[i];
        if (threadIdx.x > 0) { // Moved this line down
            sdata[threadIdx.x] += sdata[threadIdx.x - 1];
        }
    }

    __syncthreads(); // Added a new __syncthreads() here
    output[idx] = sdata[threadIdx.x];
}
