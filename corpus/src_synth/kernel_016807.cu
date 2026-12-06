// task: Compute 1D Elementary Cellular Automata Rule 184 next state for int8 cells with absorbing boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array, out: output array, N: number of cells
// bounds: N > 0
// launch: threads per block = min(N, 256), blocks per grid = (N + 255) / 256
extern "C" __global__ void kernel_entry(int8_t* in, int8_t* out, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const int8_t left = (idx == 0) ? 0 : in[idx - 1];
    const int8_t right = (idx == N - 1) ? 0 : in[idx + 1];
    out[idx] = (left & right) ? 0 : (in[idx] | (left ^ right));
}
