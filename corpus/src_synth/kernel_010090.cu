// task: Compute discounted cash flows (float) for a stream of future payments, store in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* payments - input array of future payments
//         float discount_rate - discount rate per period
//         int num_payments - number of payments
// bounds: num_payments > 0, payments and discount_rate are valid
// launch: grid-stride loop over payments

__device__ float discounted_cash_flow(float payment, float discount_rate, int period) {
    return payment / powf(discount_rate, period);
}

extern "C" __global__ void kernel_entry(float* payments, float discount_rate, float* results, int num_payments) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_payments) return;

    float discounted_value = 0.0f;
    for (int period = 0; period <= idx; ++period) {
        discounted_value += discounted_cash_flow(payments[period], discount_rate, period);
    }

    results[idx + 1] = discounted_value; // Out-of-bounds write
}
