// task: Gather sparse entries from vector to dense buffer (float, indexed read)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   indices: array of indices to gather, values: array of corresponding float values, size: number of elements in indices and values arrays, output: pointer to output buffer, stride: stride of output buffer
// bounds: 0 <= indices[i] < size for all i, size > 0, stride > 0
// launch: grid-stride loop, max threads per block = 256

extern "C" __global__ void kernel_entry(const int* indices, const float* values, int size, float* output, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        atomicAdd(&output[indices[idx] * stride], values[idx]);
    }
}
