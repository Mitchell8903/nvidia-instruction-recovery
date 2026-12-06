// task: Batched gather of non-uniform samples from multiple traces, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   output (float*): Output array to store the gathered values
//         input (const float*): Input array containing the traces
//         indices (const int*): Array of indices indicating where to sample from each trace
//         numTraces (int): Number of traces
//         samplesPerTrace (const int*): Array indicating how many samples to take from each trace
// bounds: output, input, indices must be valid pointers; indices are in [0, numSamples-1]; samplesPerTrace is non-negative
// launch: Grid size: ceil(numTraces / blockDim.x), Block size: blockDim.x
extern "C" __global__ void kernel_entry(float* output, const float* input, const int* indices, int numTraces, const int* samplesPerTrace) {
    const int traceId = blockIdx.x * blockDim.x + threadIdx.x;
    if (traceId >= numTraces) return;

    const int sampleCount = samplesPerTrace[traceId];
    for (int i = 0; i < sampleCount; ++i) {
        const int index = indices[traceId * sampleCount + i];
        output[traceId * sampleCount + i] = input[index];
    }
    __syncthreads(); // Divergent barrier
}
