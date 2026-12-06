// task: Perform 1D batched out-of-place float2 IFFT (radix-2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input/output array of complex numbers, batch_size: number of batches, length: size of each batch
// bounds: 0 <= i < batch_size, 0 <= j < length, data is aligned to 256 bytes
// launch: gridDim.x * blockDim.x >= length
extern "C" __global__ void kernel_entry(float* data, int batch_size, int length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        for (int b = 0; b < batch_size; ++b) {
            float2 x = {data[(b * length + idx) * 2], data[(b * length + idx) * 2 + 1]};
            // Perform inverse FFT here
            // Example: x = ifft(x);
            data[(b * length + idx) * 2] = x.x;
            data[(b * length + idx) * 2 + 1] = x.y;
        }
    }
}
