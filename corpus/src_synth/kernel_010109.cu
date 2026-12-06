// task: Evaluate an exponential function exp(-rt) (double) for discounting array elements.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* output, const double* input, double r, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = exp(-r * idx); // Race condition here
    }
}
