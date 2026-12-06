// task: Initialize particle masses from a distribution (float, Gaussian).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   m_out [output array of masses] pos [input positions]
// bounds: m_out and pos are non-null; grid size is multiple of block size; pos has enough elements for threads
// launch: N=gridDim.x * blockDim.x threads, 1 block

__device__ float gaussian(float x, float mean, float stddev) {
    return (1.0f / (stddev * sqrt(2.0f * M_PI))) * exp(-0.5f * pow((x - mean) / stddev, 2.0f));
}

extern "C" __global__ void kernel_entry(float* m_out, float* pos, int N, float mean, float stddev) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        __syncthreads(); // Moved to before the write
        float x = pos[idx];
        m_out[idx] = gaussian(x, mean, stddev);
    }
}
