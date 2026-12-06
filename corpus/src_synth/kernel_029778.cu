// task: JFA propagation, reading current state from global, writing to shared, then to global (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float jfa_kernel(float in_state, float out_state) {
    return tanh(in_state * out_state);
}

extern "C" __global__ void kernel_entry(float* in_state, float* out_state, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float shared_in[32];
    __shared__ float shared_out[32];

    shared_in[threadIdx.x] = in_state[idx];
    // Removed the second __syncthreads()

    shared_out[threadIdx.x] = jfa_kernel(shared_in[threadIdx.x], out_state[idx]);
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = 0; i < blockDim.x; ++i) {
            in_state[blockIdx.x * blockDim.x + i] = shared_out[i];
        }
    }
}
