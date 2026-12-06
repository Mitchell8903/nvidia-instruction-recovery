// task: 1D forward Db2 DWT with symmetric boundary handling (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array, out: output array, N: size of the array, stride: stride between elements, step: current step in the decomposition
// bounds: N is a power of 2, stride and step are positive integers
// launch: grid-stride loop over the elements

extern "C" __global__ void kernel_entry(float* in, float* out, int N, int stride, int step) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const int a_idx = idx - step * stride;
    const int b_idx = idx + step * stride;

    if (a_idx < 0) {
        out[idx] = in[2 * idx - a_idx]; // Removed __syncthreads()
    } else if (b_idx >= N) {
        out[idx] = in[2 * idx - b_idx + 1];
    } else {
        out[idx] = in[a_idx] + in[b_idx];
    }
}
