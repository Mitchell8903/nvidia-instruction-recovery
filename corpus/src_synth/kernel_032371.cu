// task: Calculate commodity price impact on COGS (float, sensitivity analysis, element-wise).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   prices_in: input prices array [N]
//         impacts_in: impact array [N]
//         cogs_out: output COGS array [N]
// bounds: N > 0, prices_in[i] and impacts_in[i] are valid for all i
// launch: grid-stride loop over N elements

extern "C" __global__ void kernel_entry(float* prices_in, float* impacts_in, float* cogs_out, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    float price = prices_in[idx];
    float impact = impacts_in[idx];

    // Perform element-wise calculation: COGS = price * impact
    cogs_out[idx] = price * impact;

    // Removed __syncthreads() to introduce WAR race
}
