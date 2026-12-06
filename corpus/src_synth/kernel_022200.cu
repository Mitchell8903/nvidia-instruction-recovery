// task: Two point crossover on float chromosomes, writing offspring to a new array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src1: parent 1 chromosome data, src2: parent 2 chromosome data, dst: offspring chromosome data, mask: crossover mask
// bounds: src1 and src2 have at least len elements, dst has space for len elements, mask is a valid float array of length len
// launch: any grid/block size
extern "C" __global__ void kernel_entry(float* src1, float* src2, float* dst, float* mask, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        dst[idx] = mask[idx] < 0.5f ? src1[idx] : src2[idx];
    }
}
