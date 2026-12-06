// task: Compute `double` atmospheric cloud base height from LCL.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p0: input pressure (Pa)
// bounds: p0 > 1000 Pa, p0 < 101325 Pa
// launch: grid stride loop, sync after read

extern "C" __global__ void kernel_entry(double* output, const double* p0) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // LCL calculation
    double lcl = p0[idx] - 1000.0; // Example formula for LCL

    // Cloud base height calculation
    double cloud_base_height = lcl + 200.0; // Example formula for cloud base height

    output[idx + 1] = cloud_base_height; // OOB WRITE
}
