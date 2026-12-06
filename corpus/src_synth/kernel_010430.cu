// task: Newton-Raphson for implied volatility, using `__fmaf` for BSM function calls (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float bsm_call_price(float s, float k, float t, float r, float v) {
    float d1 = (log(s / k) + (r + 0.5 * v * v) * t) / (v * sqrtf(t));
    float d2 = d1 - v * sqrtf(t);
    return s * __fmaf_rn(d1, r, -0.5 * s * exp(-d2 * d2)) - k * exp(-r * t) * __fmaf_rn(d2, 1.0f, -0.5 * k * exp(-d1 * d1));
}

__device__ float bsm_put_price(float s, float k, float t, float r, float v) {
    return bsm_call_price(k, s, t, r, v);
}

extern "C" __global__ void kernel_entry(
    const float* prices, float* implied_volatilities,
    float s, float k, float t, float r, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Introduce out-of-bounds read by relaxing the bounds check
        float target_price = prices[idx];
        float low = 0.01f; // Lower bound for implied volatility
        float high = 2.0f; // Upper bound for implied volatility
        float mid, call_value, put_value;

        while (high - low > 1e-5f) {
            mid = (low + high) * 0.5f;
            call_value = bsm_call_price(s, k, t, r, mid);
            put_value = bsm_put_price(s, k, t, r, mid);

            if ((target_price - call_value > 0 && target_price - put_value < 0) ||
                (target_price - call_value < 0 && target_price - put_value > 0)) {
                high = mid;
            } else if (target_price - call_value > 0 && target_price - put_value > 0) {
                low = mid;
            } else {
                break;
            }
        }

        implied_volatilities[idx] = (low + high) * 0.5f;
    }
}
