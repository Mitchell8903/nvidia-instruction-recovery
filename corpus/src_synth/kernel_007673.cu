// task: Calculate density using `double` precision for kernel evaluation
// injection_type: safe

// args:   in_data: input data array, n: number of elements, out_data: output density array
// bounds: 0 <= i < n
// launch: grid-stride loop over n

#include <cuda_runtime.h>

__device__ double calculateDensity(double value) {
    return value * 0.5; // Simplified example density calculation
}

extern "C" __global__ void kernel_entry(const double* in_data, double* out_data, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double density = calculateDensity(in_data[i]);
        out_data[i] = density;
    }
}
