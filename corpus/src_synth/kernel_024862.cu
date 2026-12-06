// task: Apply tanh activation to a double vector for certain non-linear models.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_output: output array of doubles (size N), d_input: input array of doubles (size N)
// bounds: N > 0, d_output and d_input are valid arrays of size N
// launch: grid-stride loop, each thread processes one element
extern "C" __global__ void kernel_entry(double* d_output, const double* d_input, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) {  // Change from >= to <= to introduce OOB read
        d_output[i] = tanh(d_input[i]);
    }
}
