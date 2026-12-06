// task: Calculate digital call option payoff (float) at maturity.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* prices,   // args: stock price at maturity
    const float strike,     // args: strike price of the option
    int count,              // args: number of options to evaluate
    float* results)         // args: output array for call option payoffs
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count)
    {
        float payoff = prices[idx] - strike;
        results[idx] = max(payoff, 0.0f);
    }
}
