// task: Batched syndrome decoding with precomputed lookup table in texture memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float *lookup_table, // lookup table in texture memory
    float *results,           // output results
    const int *indices,        // indices for lookup
    int num_elements)          // number of elements to decode
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        int index = indices[idx];
        float result = __ldg(&lookup_table[index]); // read from texture memory
        results[idx] = result; // WAW data race: multiple threads write to the same address without coordination
    }
}
