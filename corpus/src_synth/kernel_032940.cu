// task: Calculate the imaginary part of each complex amplitude (double, element-wise, from complex<double>)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double getImaginary(const double2& c) {
    return c.y;
}

extern "C" __global__ void kernel_entry(double* output, const double2* input, size_t n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change from < to <= to introduce OOB read
        output[idx] = getImaginary(input[idx]);
    }
}
