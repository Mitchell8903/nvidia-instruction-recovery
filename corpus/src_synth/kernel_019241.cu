// task: Combine 8 SGM path costs (float, element-wise minimum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of 8 SGM path costs, out: output array with element-wise minimums
// bounds: in and out arrays have at least len elements
// launch: in/out are aligned to warp size; len is a multiple of 8

extern "C" __global__ void kernel_entry(float* in, float* out, int len) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= len) return;

    __shared__ float shared[8];
    shared[threadIdx.x] = in[idx];

    // Removed the synchronization barrier here
    for (int s = 1; s < 4; s <<= 1) {
        if (threadIdx.x < s && threadIdx.x + s < 8) {
            shared[threadIdx.x] = fminf(shared[threadIdx.x], shared[threadIdx.x + s]);
        }
        // The barrier should be here
    }

    out[idx] = shared[0];
}
