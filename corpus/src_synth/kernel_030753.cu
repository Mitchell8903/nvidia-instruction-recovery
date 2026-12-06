// task: Modal synthesis mode accumulation for sound generation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input signal, out: output signal, modalWeights: weights of each mode, numModes: number of modes, blockSize: size of block
// bounds: in and out are float arrays with length at least blockSize * gridDim.x, modalWeights is a float array with length at least numModes
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* in, float* out, const float* modalWeights, int numModes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float result = 0.0f;
    for (int i = 0; i < numModes; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        result += modalWeights[i] * in[idx];
    }
    out[idx] = result;
}
