// task: Calculate average saturation over an entire layer (float, reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input float array representing saturation values
// bounds: data is a 1D array of size N
// launch: gridDim.x * blockDim.x = N

__device__ __forceinline__ float average_saturation(float* data, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    sdata[tid] = (tid < n) ? data[tid] : 0.0f;
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    __syncthreads(); // Remove this line to introduce the race

    return (tid == 0) ? sdata[0] / n : 0.0f;
}

extern "C" __global__ void kernel_entry(float* data, float* output, int N) {
    *output = average_saturation(data, N);
}
