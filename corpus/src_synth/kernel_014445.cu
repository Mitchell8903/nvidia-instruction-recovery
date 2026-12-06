// task: 1D SWT level 3 decomposition (Haar, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input data array, output: output data array, N: size of the array
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x = ceil(N / 2)
extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    int evenIdx = idx * 2;
    int oddIdx = evenIdx + 1;

    float evenVal = input[evenIdx];
    float oddVal = input[oddIdx];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[idx] = (evenVal + oddVal) / sqrtf(2.0f);
    output[N / 2 + idx] = (evenVal - oddVal) / sqrtf(2.0f);
}
