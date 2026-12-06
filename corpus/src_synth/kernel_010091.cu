// task: Compute discounted cash flows (double) for a stream of future payments, store in global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cf[] - input array of future cash flows (double), n - number of cash flows, discount_rate - double rate at which to discount the cash flows.
// bounds: n > 0, discount_rate is a valid double.
// launch: grid-stride loop over all cash flows.

__device__ __forceinline__ double apply_discount(double cf, int t, double discount_rate) {
    return cf / pow(discount_rate, t);
}

extern "C" __global__ void kernel_entry(double *cf, double *result, int n, double discount_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Out-of-bounds read: change "< n" to "<= n"
        result[idx] = apply_discount(cf[idx], idx, discount_rate);
    }
}
