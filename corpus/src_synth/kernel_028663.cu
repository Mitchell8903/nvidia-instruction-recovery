// task: Swap two float embedding vectors in global memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   v1 - pointer to first vector, v2 - pointer to second vector, size - number of elements in each vector
// bounds: size > 0
// launch: grid-stride loop, block size must be 1
extern "C" __global__ void kernel_entry(float* v1, float* v2, int size) {
    long long idx = blockIdx.x;
    if (threadIdx.x < size) { // divergent_thread vulnerability injection
        float temp = v1[idx];
        v1[idx] = v2[idx];
        v2[idx] = temp;
    }
}
