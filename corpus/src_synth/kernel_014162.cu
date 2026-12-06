// task: 1D forward Haar DWT processing int32 data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array of int32, out: output array of int32, N: size of arrays
// bounds: N is a power of 2
// launch: grid-size = (N/2)/block-size + 1, block-size must be even
extern "C" __global__ void kernel_entry(int* in, int* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * 2;

    if (idx < N / 2) {
        const int lo = in[idx * 2];
        const int hi = in[idx * 2 + 1];
        out[idx] = lo + hi; // Removed __syncthreads()
        out[idx + N / 2] = lo - hi;
    }
}
