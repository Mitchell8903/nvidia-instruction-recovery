// task: Batched gather operation (different indices per batch)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input data array of floats, indices: array of int indices, output: output data array of floats, batchSize: number of batches, dataSize: size of each data element
// bounds: 0 <= indices[i] < dataSize for all i in [0, batchSize)
// launch: batchSize x 1

extern "C" __global__ void kernel_entry(float* data, int* indices, float* output, int batchSize, int dataSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batchSize) {
        const int i = indices[idx];
        if (i >= 0 && i < dataSize) {
            // Injected WAW race: plain non-atomic write instead of atomicAdd
            output[i] = data[i];
        } else {
            output[idx] = 0.0f; // or some default value
        }
    }
}
