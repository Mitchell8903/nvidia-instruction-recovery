// task: Calculate dot product of `int8` vectors with `float` accumulation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   v1 - pointer to first int8 vector
//         v2 - pointer to second int8 vector
//         n  - number of elements in vectors
// bounds: none (assumed to be valid pointers and positive n)
// launch: grid-stride loop, one block per element
extern "C" __global__ void kernel_entry(int8_t* v1, int8_t* v2, float* result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += static_cast<float>(v1[idx]) * static_cast<float>(v2[i]);
    }
    result[0] = sum; // WAW data race introduced
}
