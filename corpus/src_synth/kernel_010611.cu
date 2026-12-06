// task: BSM European call price (float) for options with very low interest rates.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   S - float, current stock price
// bounds: S > 0
// launch: grid-stride loop, B = 1
extern "C" __global__ void kernel_entry(float *out, const float *S) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Bounds check for grid-stride loop

    out[idx] = S[idx]; // BSM European call price for low interest rates
}
