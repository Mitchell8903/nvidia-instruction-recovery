// task: Unpack a single int32 value into 4 int8 values
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   packedInt: the input integer to unpack
// bounds: none
// launch: any grid/block size
extern "C" __global__ void kernel_entry(int32_t *packedInt, int8_t *unpackedBytes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx == 0) {
        int32_t value = packedInt[0];
        
        // Injected race here: missing __syncthreads()
        unpackedBytes[0] = static_cast<int8_t>((value >> 24) & 0xFF);
        unpackedBytes[1] = static_cast<int8_t>((value >> 16) & 0xFF);
        unpackedBytes[2] = static_cast<int8_t>((value >> 8) & 0xFF);
        unpackedBytes[3] = static_cast<int8_t>(value & 0xFF);
    }
}
