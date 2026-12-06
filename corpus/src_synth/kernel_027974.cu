// task: Overdrive distortion (float, tanh curve, out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float array of size N, output: float array of size N
// bounds: N > 0, grid and block sizes are positive integers
// launch: Grid stride loop over input

__device__ float tanh_curve(float x) {
    return tanhf(x);
}

extern "C" __global__ void kernel_entry(float *input, float *output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = tanh_curve(input[idx]); // Removed if (idx < static_cast<long long>(N))
}
