// task: Replacement strategy: Replace parents with offspring if offspring are fitter.
// injection_type: safe

#include <cuda_runtime.h>

// args:   parents (float*), offspring (float*), fitness (float*), num_parents (int), offspring_size (int)
// bounds: num_parents > 0, offspring_size > 0, fitness length matches offspring size
// launch: grid stride loop over parents

extern "C" __global__ void kernel_entry(float* parents, float* offspring, float* fitness, int num_parents, int offspring_size) {
    int parent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (parent_idx < num_parents) {
        for (int i = 0; i < offspring_size; ++i) {
            if (fitness[i] > fitness[parent_idx]) {
                parents[parent_idx * offspring_size + i] = offspring[parent_idx * offspring_size + i];
            }
        }
    }
}
