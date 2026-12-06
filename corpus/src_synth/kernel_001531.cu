// task: Pad sequences for bidirectional RNNs by reversing and then padding (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* lengths, int batchSize, int seqLen, int vecSize) {
    const int batchIdx = blockIdx.x;
    const int seqIdx = threadIdx.x;

    if (batchIdx >= batchSize || seqIdx >= seqLen) return;

    const int totalElements = batchSize * seqLen * vecSize;
    const long long inputOffset = ((long long)batchIdx * seqLen + (long long)seqLen - 1 - (long long)seqIdx) * vecSize;
    const long long outputOffset = ((long long)batchIdx * seqLen + (long long)seqIdx) * vecSize;

    for (int i = 0; i < vecSize; ++i) {
        __syncthreads(); // Remove this barrier
        output[outputOffset + i] = input[inputOffset + i];
    }
}
