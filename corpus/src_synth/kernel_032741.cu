// task: Apply CNOT gate on control `c`, target `t` (complex<float>, in-place state vector)
// injection_type: raw_data_race

// args:   c - index of control qubit, t - pointer to complex state vector, n - number of qubits
// bounds: 0 <= c < n, t is aligned to 16 bytes, n <= 512
// launch: grid stride loop

#include <cuda_runtime.h>

__device__ void apply_cnot(int c, float* t, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (1LL << n)) return;

    const int mask = 1LL << c;
    if ((idx & mask) != 0) {
        __syncthreads(); // Remove this barrier
        float temp = t[idx ^ mask];
        t[idx ^ mask] = -t[idx];
        t[idx] = temp;
    }
}

extern "C" __global__ void kernel_entry(int c, float* t, int n) {
    apply_cnot(c, t, n);
}
