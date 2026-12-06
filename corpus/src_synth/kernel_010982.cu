// task: Perform scenario analysis for commodity prices (double, stress historical prices, reprice)
// injection_type: safe

#include <cuda_runtime.h>

// args:   price_data - pointer to input double array of historical prices
// bounds: price_data points to a valid array of length num_prices * history_length
// launch: grid-stride loop over each price with 1 block per price and threads_per_price = 1
extern "C" __global__ void kernel_entry(double* price_data, int num_prices, int history_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_prices) return;

    for (int i = 0; i < history_length; ++i) {
        price_data[idx * history_length + i] *= 1.05; // Stress historical prices by 5%
    }
}
