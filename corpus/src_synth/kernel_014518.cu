// task: 1D forward Haar DWT using warp-level prefix sums for downsampling (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int idx = bid + tid;

    if (idx >= size) return;

    __shared__ float s_data[32];

    s_data[tid] = input[idx];
    // Removed the syncthreads here
    for (int s = 1; s < 32; s *= 2) {
        if (tid >= s) {
            s_data[tid] += s_data[tid - s];
        }
        __syncthreads();
    }

    output[idx] = s_data[31];
}
