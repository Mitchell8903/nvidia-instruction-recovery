// task: MoM compute Green's function for homogeneous medium (complex float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input complex float data, size - number of elements in data
// bounds: size > 0
// launch: grid-stride loop, block_size must be power of two
extern "C" __global__ void kernel_entry(float2* data, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bs = blockDim.x;
    const long long idx = static_cast<long long>(bid * bs + tid);

    if (idx < size) {
        // Example operation: compute square of the real part
        data[idx].y *= data[idx].y;  // Swap read and write
        __syncthreads();
        data[idx].x *= data[idx].x;
    }
}
