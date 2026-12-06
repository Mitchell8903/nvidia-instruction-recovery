// task: RGB color inversion (float, 1.0 - C[i])
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   C[] - input/output array of floats representing RGB colors, n - number of elements
// bounds: C must have at least n*3 elements (n RGB triplets)
// launch: grid-stride loop, each thread processes one RGB triplet

extern "C" __global__ void kernel_entry(float *C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        C[idx*3+2] = 1.0f - C[idx*3+2]; // Remove __syncthreads() here
        C[idx*3] = 1.0f - C[idx*3];
        C[idx*3+1] = 1.0f - C[idx*3+1];
    }
}
