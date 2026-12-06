// task: Restrict values from fine to coarse grid (AMR, averaging, float)
// injection_type: oob_write

// args:   fineGridValues: input array of fine grid values, coarseGridValues: output array of coarse grid values, fineGridStride: stride between elements in the fine grid, coarseGridStride: stride between elements in the coarse grid, numCoarseElements: number of elements to compute in the coarse grid
// bounds: fineGridValues and coarseGridValues are properly allocated and accessible. fineGridStride and coarseGridStride are positive. numCoarseElements is non-negative.
// launch: gridDim.x * blockDim.x >= (numCoarseElements + fineGridStride - 1) / fineGridStride

extern "C" __global__ void kernel_entry(float* fineGridValues, float* coarseGridValues, int fineGridStride, int coarseGridStride, int numCoarseElements) {
    long long coarseIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (coarseIndex >= numCoarseElements) return;

    float sum = 0.0f;
    for (int i = 0; i <= fineGridStride; ++i) { // Change from '<' to '<='
        long long fineIndex = coarseIndex * fineGridStride + i;
        sum += fineGridValues[fineIndex];
    }

    __syncthreads();

    coarseGridValues[coarseIndex] = sum / fineGridStride;
}
