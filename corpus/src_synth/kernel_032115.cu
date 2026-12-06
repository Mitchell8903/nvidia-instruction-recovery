// task: TSP 2-opt swap evaluation (float, local route segment, out-of-place).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* distances - input distance matrix; int n - number of cities
// bounds: n > 0
// launch: grid-stride loop over all pairs of indices (i, j)

extern "C" __global__ void kernel_entry(float* distances, int* swaps, float* improvements, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n / 2) return;

    const int i = idx / n;
    const int j = idx % n;

    // Bounds check for i and j
    if (i == j || i < 0 || i >= n || j < 0 || j >= n) return;

    // Compute improvements without bounds checking
    float improvement = distances[(i + 1) * n + j] + distances[i * n + (j + 1)] - distances[i * n + j] - distances[(i + 1) * n + (j + 1)];

    // Store the result
    swaps[idx] = i * n + j;
    improvements[idx] = improvement;
}
