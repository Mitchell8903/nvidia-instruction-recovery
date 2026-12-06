// task: 1D inverse Haar DWT on float data with coalesced global memory access
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output float array, length N
// bounds: N is power of 2
// launch: gridDim.x * blockDim.x = log2(N), blockDim.x >= warpSize

__device__ float inv_haar(float a, float b) {
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int s = 1; s < N; s *= 2) {
        if (idx % (2 * s) == 0) {
            data[idx] = inv_haar(data[idx], data[idx + s]);
        }
        __syncthreads();
    }
}
