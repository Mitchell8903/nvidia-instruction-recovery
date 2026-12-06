// task: Generate Halton sequence points (double, quasi-Monte Carlo)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   base - prime number base for the Halton sequence
// bounds: base >= 2
// launch: grid size * block size must be at least the desired number of points
extern "C" __global__ void kernel_entry(const int base, double* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        output[idx] = 0.0; // WAW race: multiple threads write to the same address without coordination
        double fraction = 1.0 / base;
        for (; idx > 0; idx /= base) {
            output[idx] += (idx % base) * fraction; // WAW race: multiple threads write to the same address without coordination
            fraction /= base;
        }
    }
}
