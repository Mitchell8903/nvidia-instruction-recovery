// task: PageRank SpMV part for CSR graph (float scores)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* scores,
    const int* rowPtr,
    const int* colInd,
    float* outScores,
    int numVertices)
{
    int vertex = blockIdx.x * blockDim.x + threadIdx.x;

    if (vertex >= numVertices) return;

    float sum = 0.0f;
    for (int i = rowPtr[vertex]; i < rowPtr[vertex + 1]; ++i)
    {
        sum += scores[colInd[i]];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    outScores[vertex] = sum;
}
