// task: Generate float2 twiddle factors for 1D IFFT
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int N) {
    // args:   output (float pointer): output array
    //         input  (const float pointer): input array
    //         N      (int): size of the IFFT
    // bounds: N must be a power of two
    // launch: grid stride loop with blockDim.x == 1

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float2 twiddle_factor = make_float2(cos(-2.0f * M_PI * tid / N), sin(-2.0f * M_PI * tid / N));
    // Remove the synchronization barrier here
    output[tid] = input[tid] * twiddle_factor.x - input[N - tid - 1] * twiddle_factor.y;
}
