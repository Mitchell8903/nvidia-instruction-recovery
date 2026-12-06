// task: Batched 1D FFT using `cuFFT` compatible data layout for optimal performance
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data array (complex)
//         output: pointer to output data array (complex)
//         N: number of elements in the batch and FFT size
// bounds: N > 0, input/output are aligned to double4
// launch: grid-stride loop, linear memory access

extern "C" __global__ void kernel_entry(float2* input, float2* output, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    output[tid + 1] = input[tid]; // OOB write
}
