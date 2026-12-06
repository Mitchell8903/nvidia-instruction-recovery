// task: Compute the natural logarithm (float) of an array of prices using __logf.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prices: pointer to input prices array; n: number of elements in prices
// bounds: prices is a valid pointer, 0 < n <= MAX_N where MAX_N is known at compile time
// launch: any grid/block size
extern "C" __global__ void kernel_entry(float* prices, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    prices[idx] = __logf(prices[idx]);  // Remove __syncthreads()
}
