// task: 1D inverse Db2 DWT on half data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in - input data array
//         out - output data array
// bounds: in and out must be of size N, where N is a power of 2
// launch: grid size: (N/2)/block_size, block size: any power of 2 <= warpSize

__device__ float inv_db2_dwt(float* in, int idx) {
    float x0 = __ldg(in + idx);
    float x1 = __ldg(in + idx + 1);
    return (x0 - x1) * M_SQRT1_2;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    out[idx] = inv_db2_dwt(in, idx); // Missing __syncthreads() here
}
