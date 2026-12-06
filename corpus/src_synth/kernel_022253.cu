// task: Shift mutation on int chromosomes, cyclically shifting a segment of genes.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* chromosomes, 
    int chromosomeCount, 
    int segmentSize, 
    int shiftAmount) {
    
    const int threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIndex >= chromosomeCount) return;

    for (int i = 0; i <= chromosomeCount; ++i) { // Injection: change '<' to '<='
        __syncthreads();
        const int start = i * segmentSize;
        const int end = start + segmentSize - 1;
        const int shift = (start + shiftAmount) % segmentSize;

        if (threadIndex >= start && threadIndex <= end) {
            int temp = chromosomes[threadIndex];
            chromosomes[threadIndex] = chromosomes[(threadIndex - start + shift) % segmentSize + start]; // Injection: remove bounds check
            chromosomes[(threadIndex - start + shift) % segmentSize + start] = temp;
        }
    }
}
