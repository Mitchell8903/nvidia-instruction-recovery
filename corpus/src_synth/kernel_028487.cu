// task: Segment sum pooling for float embeddings (sum segments defined by indices)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input embeddings (float), indices - segment indices (int), output - output embeddings (float), n - number of elements, k - number of segments
// bounds: 0 <= indices[i] < k for all i in [0, n)
// launch: threads per block = 256

extern "C" __global__ void kernel_entry(const float* data, const int* indices, float* output, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int idx = indices[tid];
    atomicAdd(&output[idx], data[tid]); // Removed __syncthreads() here
}
