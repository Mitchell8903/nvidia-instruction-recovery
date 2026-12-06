// task: FDM explicit scheme for a 1D option pricing PDE with a non-uniform grid (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   price[output] - array to store computed prices
// bounds: price is at least (gridSize + 2) elements long
// launch: gridSize >= 1

__device__ float fdmExplicitStep(float left, float right, float current, float alpha) {
    return 0.5f * (left - 2.0f * current + right) / alpha;
}

extern "C" __global__ void kernel_entry(float* price, int gridSize, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + 1; // Adjust for boundary padding

    if (idx > 0 && idx < gridSize) {
        float left = price[idx - 1];
        float right = price[idx + 1];
        float current = price[idx];

        price[idx] = fdmExplicitStep(left, right, current, alpha);
    }
}
