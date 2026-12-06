// task: Perform element-wise ceiling function (float, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(size)) {  // Injected out-of-bounds write vulnerability
        data[index] = ceil(data[index]);
    }
}
