// task: Compute `double` atmospheric mass stream function.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* out - output array for the stream function
// bounds: size_t size - number of elements in the output array
// launch: grid-stride loop, single block

extern "C" __global__ void kernel_entry(double* out, size_t size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double m0 = 1.0; // example initial value
    double rho = 1.0 - 0.05 * idx / size; // example density function

    out[idx] = m0 * rho; // WAW race here: multiple threads will write to the same location without coordination
}
