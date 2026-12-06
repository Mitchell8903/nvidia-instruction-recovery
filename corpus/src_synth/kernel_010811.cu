// task: Compute Delta using finite differences (double, perturb underlying, MC pricing)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   price_data: double* - input prices
// bounds: price_data is at least n_elements long
// launch: grid-stride loop, block size should divide n_elements evenly
extern "C" __global__ void kernel_entry(double* price_data, int n_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    double delta = 0.0;
    if (idx > 0) {
        delta += price_data[idx] - price_data[idx - 1];
    }
    if (idx < n_elements - 1) {
        delta += price_data[idx + 2] - price_data[idx]; // Out-of-bounds read
    }

    __syncthreads();
    price_data[idx] = delta;
}
