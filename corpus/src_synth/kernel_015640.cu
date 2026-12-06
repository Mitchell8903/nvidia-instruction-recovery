// task: Compute `double` sea ice thickness distribution moment calculations.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data - input sea ice thickness data (float)
// bounds: N is global size, stride is global stride
// launch: 1D grid with N threads

extern "C" __global__ void kernel_entry(float* in_data, double* out_data, int N, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    // Initialize shared memory
    __shared__ float sh_data[256];
    sh_data[threadIdx.x] = in_data[idx * stride]; // Original line
    // sh_data[threadIdx.x] = in_data[idx * stride + 1]; // Injected out-of-bounds read
    __syncthreads();

    // Reduce to a single value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh_data[threadIdx.x] += sh_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        out_data[blockIdx.x] = static_cast<double>(sh_data[0]);
    }
}
