// task: Batched polynomial coefficient bit packing for storage efficiency.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char *output,  // pointer to output buffer
    const char *input,  // pointer to input buffer with polynomial coefficients
    int num_polynomials,  // number of polynomials in the batch
    int degree_per_poly  // degree of each polynomial in the batch
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_polynomials * (degree_per_poly + 1)) {
        return;
    }

    int poly_index = tid / (degree_per_poly + 1);
    int coeff_index = tid % (degree_per_poly + 1);

    int input_offset = poly_index * (degree_per_poly + 1) * sizeof(char);
    int output_offset = poly_index * (degree_per_poly + 1) * sizeof(int);

    char coeff_char = input[input_offset + coeff_index];
    int coeff_int = static_cast<int>(coeff_char);

    // Remove __syncthreads() to introduce a read-after-write race
    output[output_offset + coeff_index] = static_cast<char>(coeff_int);
}
