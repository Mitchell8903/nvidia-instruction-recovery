// task: Discount cash flows (float, exponential decay, vector)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *flows - input cash flows; int n - number of cash flows; float rate - discount rate
// bounds: n > 0, rate >= 0
// launch: n threads in a single block

__device__ float expf_safe(float x) {
    return __expf(x);
}

extern "C" __global__ void kernel_entry(float *flows, int n, float rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= static_cast<long long>(n)) {
        return;
    }

    flows[idx] *= expf_safe(-rate * idx); // Removed __syncthreads() here
}
