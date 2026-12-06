// task: Compute Delta using finite differences (float, perturb underlying, MC pricing)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   price: input float array, n: size of the array, dt: float time step, perturb: float perturbation value
// bounds: price[0:n] is valid; n > 0, dt > 0, perturb is within [-1.0, 1.0]
// launch: grid-stride loop; no bounds checks on global memory access

extern "C" __global__ void kernel_entry(float* price, int n, float dt, float perturb) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) { // Change from < to <=
        float original_price = price[idx];
        price[idx] += perturb * dt; // Out-of-bounds write here
        float delta = price[idx] - original_price;
        price[idx] = original_price; // restore the original price for other operations
    }
}
