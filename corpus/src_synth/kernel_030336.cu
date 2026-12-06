// task: FEM assemble local capacitance matrix (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float computeCapacitance(float k1, float k2) {
    return k1 * k2 / (k1 + k2);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ k,
    float* __restrict__ C,
    int nNodes
) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nNodes) return;

    float c = 0.0f;
    for (int i = 0; i < nNodes; ++i) {
        if (i != node && k[i] > 0.0f) {
            C[node] = computeCapacitance(k[node], k[i]); // WAW data race here
        }
    }
}
