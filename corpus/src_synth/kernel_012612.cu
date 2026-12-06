// task: Perform matrix reordering (COO to COO, float, reverse Cuthill-McKee ordering)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* rowPtr,
    const int* colInd,
    float* data,
    int numNodes,
    int* order)
{
    extern __shared__ int sharedRowPtr[];
    extern __shared__ int sharedColInd[];
    extern __shared__ float sharedData[];

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= numNodes) return;

    int start = rowPtr[globalIdx];
    int end = rowPtr[globalIdx + 1];

    for (int i = start; i < end; ++i)
    {
        sharedRowPtr[threadIdx.x] = globalIdx;
        sharedColInd[threadIdx.x] = colInd[i];
        sharedData[threadIdx.x] = data[i];
        __syncthreads();

        int minDist = numNodes;
        for (int j = 0; j < blockDim.x; ++j)
        {
            if (sharedColInd[j] < globalIdx && rowPtr[sharedColInd[j]] - rowPtr[sharedColInd[j] + 1] < minDist)
            {
                minDist = rowPtr[sharedColInd[j]] - rowPtr[sharedColInd[j] + 1];
            }
        }

        order[globalIdx] = globalIdx;
    }
}
