// task: Evaluate network resilience using double precision (double, critical path analysis).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input double array, n: size of array, threshold: double
// bounds: n > 0, threshold >= 0
// launch: grid-stride loop, uniform block-size launch
extern "C" __global__ void kernel_entry(double* data, int n, double threshold) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(n)) {
        double value = data[index];
        if (value > threshold) {
            data[index] = 1.0; // WAW race here
        } else {
            data[index] = 0.0; // WAW race here
        }
    }
}
