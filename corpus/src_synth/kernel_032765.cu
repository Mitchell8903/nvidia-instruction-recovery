// task: Compute squared amplitudes for all basis states (float, from complex<float> state vector)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   states (complex<float>), num_states (int)
// bounds: num_states > 0, states has at least num_states elements
// launch: gridDim.x * blockDim.x >= num_states

extern "C" __global__ void kernel_entry(float* states, int num_states) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_states) {
        float re = states[2 * idx];
        float im = states[2 * idx + 1];
        states[2 * idx] = re * re - im * im;
        states[2 * idx + 1] = 2 * re * im;
        if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
    }
}
