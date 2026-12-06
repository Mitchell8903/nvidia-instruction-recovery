// task: Compute `int` mask for areas exceeding specific wind threshold using atomic operations.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_wind_speeds: input array of wind speeds (float)
// bounds: N is number of elements in d_wind_speeds
// launch: grid-stride loop over N with block size up to 256

extern "C" __global__ void kernel_entry(float* d_wind_speeds, int* d_masks, float threshold) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long N = gridDim.x * blockDim.x;

    __shared__ float s_wind_speeds[256];
    __shared__ int s_masks[256];

    if (idx < N) {
        s_wind_speeds[threadIdx.x] = d_wind_speeds[idx];
        s_masks[threadIdx.x] = 0;
        __syncthreads();
    }

    for (long long i = idx; i < N; i += gridDim.x * blockDim.x) {
        if (s_wind_speeds[i % blockDim.x] > threshold) {
            atomicAdd(&d_masks[i / blockDim.x], 1 << (i % blockDim.x));
        }
    }

    __syncthreads();
}
