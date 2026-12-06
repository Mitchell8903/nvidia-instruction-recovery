// task: Perform integer to float conversion for an int32 embedding vector
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* embeddings, float* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    // Inject WAW data race: replace atomicAdd with a plain write
    output[index] = static_cast<float>(embeddings[index]);
}
