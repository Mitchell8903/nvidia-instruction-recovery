// task: Float 1D Spread Spectrum Direct Sequence (DSSS) spreading
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data_in - input signal, N elements float
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* data_out, const float* data_in, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Modified line to introduce out-of-bounds write
        data_out[idx] = data_in[idx];
    }
}
