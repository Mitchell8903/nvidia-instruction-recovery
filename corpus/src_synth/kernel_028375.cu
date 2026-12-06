// task: Batched Delta coefficients for 13 float MFCCs, using `__ldg` for input
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_delta(float a, float b, float c) {
    return __ldg(&b) - __ldg(&a);
}

extern "C" __global__ void kernel_entry(const float* x, int batch_size, int mfcc_count) {
    const int sample_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_id >= batch_size) return;

    float delta_coeffs[13];
    for (int i = 0; i < mfcc_count - 2; ++i) {
        long long idx_a = static_cast<long long>(sample_id) * mfcc_count + i;
        long long idx_b = idx_a + mfcc_count;
        long long idx_c = idx_b + mfcc_count;

        delta_coeffs[i] = calculate_delta(x[idx_a], x[idx_b], x[idx_c]);
    }

    // The last two MFCCs don't have a delta, so copy them as is
    for (int i = mfcc_count - 2; i < mfcc_count; ++i) {
        long long idx = static_cast<long long>(sample_id) * mfcc_count + i;
        if (threadIdx.x == 0) { __syncthreads(); } // Introduce divergence at the barrier
        delta_coeffs[i] = __ldg(&x[idx]);
    }

    // Store the results back to global memory if needed
}
