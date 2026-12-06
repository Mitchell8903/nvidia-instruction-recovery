// task: SSSP on directed weighted graph using CSR (float weights)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vCount: number of vertices
// bounds: 0 <= u, v < vCount, weight > 0
// launch: grid-stride loop over vertices
extern "C" __global__ void kernel_entry(int* d_out, const int* d_adjListOffsets, const int* d_adjLists, const float* d_weights, int vCount) {
    long long u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= vCount) return;

    __shared__ float dists[256];
    dists[threadIdx.x] = u == 0 ? 0.0f : __FLT_MAX__;
    __syncthreads();

    for (int iter = 1; iter < vCount; ++iter) {
        dists[threadIdx.x] = min(dists[threadIdx.x], __ldg(&d_weights[d_adjListOffsets[u] + threadIdx.x])); // OOB READ here
        __syncthreads();
    }

    d_out[u] = dists[threadIdx.x];
}
