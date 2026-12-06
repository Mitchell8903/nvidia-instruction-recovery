// task: Price-responsive load model adjustment (elasticity calculation, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   price: float - current price of the product
//         demand: int* - array of historical demand data, size gridDim.x * blockDim.x
//         elasticity: float* - output array for calculated elasticities, size gridDim.x * blockDim.x
// bounds: none
// launch: 1D block and grid
extern "C" __global__ void kernel_entry(float price, int* demand, float* elasticity) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < blockDim.x * gridDim.x) {
        int current_demand = demand[idx];
        
        // Avoid division by zero
        if (current_demand == 0) {
            elasticity[idx] = 0.0f;
        } else {
            elasticity[idx] = ((float)(current_demand - price) / current_demand) * price;
        }
    }
}
