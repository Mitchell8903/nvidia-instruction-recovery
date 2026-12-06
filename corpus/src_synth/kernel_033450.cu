// task: Perform batched 1024-bit modular exponentiation (`base^exp mod m`, varying moduli)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   base - input base, exp - input exponent, mod - array of modulus values, output - array to store results
// bounds: base and exp are positive integers, mod is a non-empty array with each element positive and less than 1024 bits
// launch: grid size should be at least ceil(num_elements/256), block size should be 256

extern "C" __global__ void kernel_entry(int* base, int* exp, int* mod, int* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_elements = gridDim.x * blockDim.x;

    for (int i = bid + tid; i < num_elements; i += blockDim.x * gridDim.x) {
        int b = base[i];
        int e = exp[i];
        int m = mod[i];
        output[i] = 1;
        int temp = b % m;

        while (e > 0) {
            if (e & 1) {
                output[i] = (output[i] * temp) % m; // Remove __syncthreads() here
            }
            temp = (temp * temp) % m;
            e >>= 1;
        }
    }
}
