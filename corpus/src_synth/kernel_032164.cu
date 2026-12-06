// task: Calculate holding cost (float, per item, element-wise multiply).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   costs: input holding costs per item (input, float*, n), weights: weights of items (input, float*, n)
// bounds: n > 0, costs[i] and weights[i] are valid floats for all i in [0, n-1]
// launch: grid-stride loop, block size independent
extern "C" __global__ void kernel_entry(float* costs, float* weights, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        costs[idx] *= weights[idx];
    }
}
