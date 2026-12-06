// task: Apply Toffoli gate (CCNOT) on `c1, c2, t` (complex<float>, in-place state vector)
// injection_type: safe

#include <cuda_runtime.h>

// args:   c1: control bit 1, c2: control bit 2, t: target bit
// bounds: c1 and c2 must be within the valid range of the state vector indices
// launch: grid-stride loop, each thread operates on a different element in the state vector

__device__ void apply_ccnot(float* state, int n, int c1, int c2, int t) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    __shared__ float shared_state[3];
    shared_state[0] = state[index * 3 + 0]; // real part
    shared_state[1] = state[index * 3 + 1]; // imag part
    shared_state[2] = state[index * 3 + 2]; // unused

    __syncthreads();

    if (c1 >= n || c2 >= n) return;

    int control1 = (index >> c1) & 1;
    int control2 = (index >> c2) & 1;

    if (control1 && control2) {
        float temp_real = shared_state[0];
        shared_state[0] = -shared_state[0];
        state[index * 3 + 0] = temp_real;
    }

    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* state, int n, int c1, int c2, int t) {
    apply_ccnot(state, n, c1, c2, t);
}
