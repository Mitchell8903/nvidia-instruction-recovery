// task: 1D inverse Haar DWT processing int32 data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input array of int32 values, out_data: output array of int32 values, n: size of the array
// bounds: n must be a power of 2 and greater than or equal to 4
// launch: gridDim.x * blockDim.x >= n / 2, blockDim.x must be even
extern "C" __global__ void kernel_entry(const int32_t* in_data, int32_t* out_data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 2) {
        const int i = idx * 2;
        const int a = in_data[i]; // OOB READ: change to in_data[i + 1]
        const int b = in_data[i + 1];
        const int A = (a + b) >> 1;
        const int B = a - b;
        out_data[idx] = A;
        out_data[idx + n / 2] = B;
    }
}
