// task: Update momentum buffer for optimizer (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* out - output array of size N to store updated momentum buffer
//        const float* in - input array of size N representing current gradients
//        float* mom - input/output array of size N for the momentum buffer
//        const float mom_rate - momentum rate (rate) parameter
// bounds: N > 0
// launch: N must be a multiple of blockDim.x

__device__ __forceinline__ void update_momentum(float& out, const float& in, float& mom, const float mom_rate) {
    mom = mom * mom_rate - in;
    out = mom;
}

extern "C" __global__ void kernel_entry(float* out, const float* in, float* mom, const float mom_rate, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        update_momentum(out[idx], in[idx], mom[idx], mom_rate);
    }
}
