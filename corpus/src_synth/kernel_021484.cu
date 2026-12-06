// task: Evaluate float moth fitness using K-dimensional test function
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: pointer to input data (float), n: number of elements (int), k: dimensionality (int)
// bounds: 0 <= i < n, 0 <= j < k
// launch: grid-stride loop with equal size blocks
extern "C" __global__ void kernel_entry(float* data, int n, int k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float fitness = 0.0f;
    for (int j = 0; j < k; ++j) {
        fitness += data[idx * k + j] * data[idx * k + j];
    }
    data[idx] = fitness;
}
