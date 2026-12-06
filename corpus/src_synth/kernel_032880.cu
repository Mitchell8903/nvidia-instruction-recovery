// task: Calculate entanglement entropy for bipartition A:B (float, eigenvalues of reduced density matrix)
// injection_type: safe

// args:   float* eigenvals: pointer to array of eigenvalues
// bounds: 1 <= num_eigenvals <= 1024
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ float calculate_entropy(float value) {
    if (value > 0.0f) {
        return value * log2(value);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* eigenvals, float* entropy, int num_eigenvals) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_eigenvals) {
        float value = eigenvals[index];
        atomicAdd(entropy, calculate_entropy(value));
    }
}
