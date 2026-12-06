// task: DES encrypt N blocks (with key material from texture memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, float key_material, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load input data from global memory
    char input_data = input[idx];

    // Use key material for DES encryption
    char encrypted_data = input_data ^ static_cast<char>(key_material);

    // Introduce barrier divergence by checking thread index inside the loop
    if (threadIdx.x < 32) {
        __syncthreads();
    }

    // Store output data to global memory
    output[idx] = encrypted_data;
}
