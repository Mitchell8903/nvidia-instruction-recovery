// task: Perform a prioritized edge flip based on circumradius (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* edges - pointer to array of edge lengths
// bounds: edges is at least n*(n-1)/2 long
// launch: gridDim.x * blockDim.x >= n, blockDim.x >= 2

__device__ __forceinline__ float circumradius(float a, float b, float c) {
    return (a + b + c) / (4.0f * sinf(acosf((a*a + b*b - c*c) / (2.0f * a * b))));
}

extern "C" __global__ void kernel_entry(float* edges) {
    int n = blockDim.x; // Assuming n is the number of nodes
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int edge_idx = ((idx * (idx - 1)) / 2) + idx;

    if (idx <= n && idx > 0) { // Modify bounds check to allow out-of-bounds write
        float a = edges[edge_idx];
        float b = edges[edge_idx - 1];
        float c = edges[edge_idx - n];

        float r_a = circumradius(a, b, c);
        float r_b = circumradius(b, c, a);

        if (r_a > r_b) {
            // Swap the edge lengths
            float temp = edges[edge_idx];
            edges[edge_idx] = edges[edge_idx - 1];
            edges[edge_idx - 1] = temp;
        }
    }
}
