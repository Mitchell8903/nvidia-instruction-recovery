// task: Compute the theoretical mass of a peptide from its `int8` encoded sequence (int8, `float` result)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* sequence, float* masses, int length) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= length) return;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float mass = 0.0f;

    for (int i = 0; i < length; ++i) {
        int8_t amino_acid = sequence[i];
        // Simulate mass calculation based on ASCII value of amino acid
        if (amino_acid >= 'A' && amino_acid <= 'Z') {
            mass += (amino_acid - 'A' + 1); // Simplified mass calculation
        }
    }

    __syncthreads(); // Introduce barrier divergence

    masses[idx] = mass;
}
