// task: Batched element-wise equality comparison for two float embedding vectors, output bool
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* vec1, // input vector 1
    const float* vec2, // input vector 2
    bool* result,     // output result
    int dim           // dimension of the vectors
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index <= dim) { // Out-of-bounds READ here
        result[index] = vec1[index] == vec2[index];
    }
}
