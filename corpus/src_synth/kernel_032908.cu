// task: Apply a general N-qubit permutation gate (complex<float>, index remapping)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* __restrict__ permutation,  // [0..N-1] Indices to remap qubits
    float* __restrict__ input_state,     // [2^(N/2)] Input state amplitudes
    float* __restrict__ output_state)    // [2^(N/2)] Output state amplitudes
{
    const int N = 2 * blockDim.x * gridDim.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N / 2)
    {
        int permuted_index = permutation[i];
        if (permuted_index >= 0 && permuted_index < N / 2)
        {
            output_state[permuted_index] = input_state[i];
        }
    }
}
