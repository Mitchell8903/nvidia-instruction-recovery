// task: Compute overlap of N-qubit state with |0...0> (complex<double>, direct amplitude access)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ptr_state: pointer to complex<double> array representing the quantum state
// bounds: 1 <= N <= 32, ptr_state points to a valid array of size at least 1 << N
// launch: gridDim.x * blockDim.x >= 1 << N

__device__ __forceinline__ double abs2(const double& x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(double* ptr_state, double* output) {
    const int N = 32; // Assuming the maximum number of qubits is 32
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (1LL << N)) {
        double state_val = abs2(ptr_state[idx]); // Removed bounds guard
        __shared__ double shared_out[32];
        shared_out[threadIdx.x] = state_val;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_out[threadIdx.x] += shared_out[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            atomicAdd(output, shared_out[0]);
        }
    }
}
