// task: Perform `int8` dot product for multiple features with `float` accumulation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - input array of int8_t vectors
//         b - input array of float vectors
//         c - output array of float results
// bounds: a and b must have the same number of elements, n
// launch: grid stride loop over n/32 elements per block

extern "C" __global__ void kernel_entry(int8_t* a, float* b, float* c, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    int i = index / 32;
    int j = index % 32;

    __shared__ float shared_b[32];
    shared_b[j] = b[i * 32 + j];

    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int idx = i * 256 + j * 32 + k * 32;
        if (idx >= n) break;
        sum += a[idx] * shared_b[k];
    }

    atomicAdd(&c[index], sum);
}
