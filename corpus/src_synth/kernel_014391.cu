// task: 1D inverse Bior2.4 DWT on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input float data, output_data: pointer to output float data, N: length of input data
// bounds: N is a power of 2 and greater than or equal to 4
// launch: grid size = (N/16), block size = 16

__device__ float bior2_4_filter_bank(float x) {
    float filter[5] = {0.2368, -0.7769, 1.1677, -0.7769, 0.2368};
    return filter[0]*x + filter[1]*__shfl_down_sync(0xFFFFFFFF, x, 1) +
           filter[2]*__shfl_down_sync(0xFFFFFFFF, x, 2) +
           filter[3]*__shfl_down_sync(0xFFFFFFFF, x, 4) +
           filter[4]*__shfl_down_sync(0xFFFFFFFF, x, 8);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float sdata[16];
    sdata[threadIdx.x] = input_data[idx];

    for (int stride = 8; stride > 0; stride >>= 1) {
        sdata[threadIdx.x] += bior2_4_filter_bank(sdata[min(threadIdx.x + stride, 15)]);
    }

    __syncthreads(); // Moved to after the read phase

    output_data[idx] = sdata[7];
}
