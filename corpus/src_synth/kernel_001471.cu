// task: Batched gather for variable length sequences with mask (int index to float32 vector).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output, 
    const float* input, 
    const int* indices, 
    const char* mask, 
    int batchSize, 
    int maxSequenceLength, 
    int vectorSize) {
    
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batchSize) return;

    for (int seq = 0; seq < maxSequenceLength; ++seq) {
        if (mask[seq * batchSize + batch]) {
            int index = indices[seq * batchSize + batch];
            if (index >= 0 && index < vectorSize) {
                // Removed __syncthreads()
                atomicAdd(&output[index * batchSize + batch], input[seq * batchSize * vectorSize + batch]);
            }
        }
    }
}
