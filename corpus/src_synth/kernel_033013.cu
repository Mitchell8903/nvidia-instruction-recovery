// task: Compute the quantum mutual information between two subsystems (float, Von Neumann entropy)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p1: probability distribution of subsystem 1 (float pointer, size n)
//         p2: probability distribution of subsystem 2 (float pointer, size m)
//         n:  number of states in subsystem 1
//         m:  number of states in subsystem 2
// bounds: 0 <= p[i] <= 1 for all i, sum(p) == 1
// launch: grid stride loop; n and m must be positive

__device__ float compute_entropy(float* prob, int size) {
    float entropy = 0.0f;
    for (int i = 0; i < size; ++i) {
        if (prob[i] > 0.0f) {
            entropy -= prob[i] * log2(prob[i]);
        }
    }
    return entropy;
}

extern "C" __global__ void kernel_entry(float* p1, float* p2, float* result, int n, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // WAW race introduced: removed the check and replaced atomicAdd with a plain write
        result[i] = compute_entropy(p1 + i * m, m);
    }
}
