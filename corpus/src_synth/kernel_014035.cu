// task: Double 1D Vector Sum Reduction (warp-level __shfl_down_sync)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input array of floats, size of the array
// bounds: size is a power of two
// launch: gridsize*blocksize must be at least size
extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;

    float sum = input[bid + tid];

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
    }

    if (tid == 0) {
        output[blockIdx.x] = sum;
    }
}
