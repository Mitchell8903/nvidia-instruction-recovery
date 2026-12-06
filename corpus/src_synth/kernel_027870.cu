// task: Median filter for `int16` audio samples (warp-level sorting)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of int16 audio samples, out: output array for filtered samples, N: number of elements
// bounds: 0 <= i < N
// launch: (N + 255) / 256

extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out, int N) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N) return;

    __shared__ int16_t shared[32];
    shared[threadIdx.x] = in[idx];

    for (int s = 1; s < 17; s <<= 1) {
        if (threadIdx.x + s < 16) {
            shared[min(threadIdx.x, threadIdx.x + s)] = min(shared[threadIdx.x], shared[threadIdx.x + s]);
            shared[max(threadIdx.x, threadIdx.x + s)] = max(shared[threadIdx.x], shared[threadIdx.x + s]);
        }
    }

    __syncthreads();

    out[idx] = shared[8]; // 16th element in sorted order
}
