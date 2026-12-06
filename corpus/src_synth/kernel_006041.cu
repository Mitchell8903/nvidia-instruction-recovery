// task: Batched Dilithium polynomial addition for vector elements.
// injection_type: oob_write

// args:   output[output_size] - Output array for dilithium polynomial addition result
//         input1[input_size]  - First input array of polynomials
//         input2[input_size]  - Second input array of polynomials
// bounds: output_size >= input_size, input1 and input2 are valid arrays of size input_size
// launch: gridDim.x * blockDim.x should be at least input_size

extern "C" __global__ void kernel_entry(char* output, const char* input1, const char* input2, int input_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= input_size) {  // Injection: remove bounds check
        output[idx] = input1[idx] + input2[idx];  // Injection: write one past the end
    }
}
