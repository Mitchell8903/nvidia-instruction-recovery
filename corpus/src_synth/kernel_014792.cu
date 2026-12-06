// task: Generate Halton float sequence with variable bases per dimension (pre-defined).
// injection_type: safe

#include <cuda_runtime.h>

// args:   n - number of elements to generate
// bounds: n > 0, bases[i] > 1 for all i, dimensions = length of bases
// launch: (n + blockDim.x - 1) / blockDim.x in x dimension

__device__ float halton_next(float *state, int base) {
    float next = state[0];
    for (int i = 0; i < 24; ++i) {
        next *= 1.0f / base;
        if (next >= 1.0f) {
            next -= floor(next);
        }
    }
    state[0] = next;
    return next;
}

extern "C" __global__ void kernel_entry(float *output, int n, const int *bases, long long *states) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float *state = reinterpret_cast<float *>(states);
    for (int i = 0; i < blockDim.y; ++i) {
        int dimension = i % blockDim.y;
        output[idx * blockDim.y + i] = halton_next(state + dimension, bases[dimension]);
    }
}
