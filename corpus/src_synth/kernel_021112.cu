// task: Perform a bitwise XOR operation on two state representations (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   s1 - First state representation (int)
// bounds: s1 and s2 are valid int values
// launch: None

extern "C" __global__ void kernel_entry(int* s1, int* s2) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove the if (idx < 1) guard to allow multiple threads to write to *s1
    int result = *s1 ^ *s2;
    *s1 = result; // Update the state with the XOR result without atomicity

    __syncthreads();
}
