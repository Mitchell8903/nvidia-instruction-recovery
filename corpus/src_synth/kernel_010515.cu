// task: Batch calculate discounted payoffs using a shared interest rate (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   payoffs - array of floating point payoffs to discount
//         discounts - array of single float discount rates
//         num_payoffs - number of payoffs to process
// bounds: 0 <= i < num_payoffs for all valid accesses
// launch: N threads where N is a multiple of the block size

extern "C" __global__ void kernel_entry(float *payoffs, const float *discounts, int num_payoffs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_payoffs) {  // Out-of-bounds read introduced here
        payoffs[idx] *= discounts[0];
    }
}
