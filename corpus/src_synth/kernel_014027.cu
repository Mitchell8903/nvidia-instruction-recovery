// task: Float 1D Voice Activity Detection (VAD) (energy-based)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_signal - Input audio signal as float array, size is N
// bounds: input_signal is at least N elements long
// launch: 1 block with N threads

__device__ float calculateEnergy(const float* signal, int index) {
    return signal[index] * signal[index];
}

extern "C" __global__ void kernel_entry(float* output, const float* input_signal, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < N) {
        output[tid] = calculateEnergy(input_signal, tid);
    }
}
