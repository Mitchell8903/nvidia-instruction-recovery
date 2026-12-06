// task: Union of two sorted float arrays, using texture memory for one input.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_output - output array to store the union result
//         d_input1 - first sorted input array
//         d_input2 - second sorted input array
//         size1    - number of elements in d_input1
//         size2    - number of elements in d_input2
// bounds: both d_input1 and d_input2 are sorted, non-empty
// launch: grid-stride loop, assumes power-of-two block size

extern "C" __global__ void kernel_entry(float* d_output, float* d_input1, float* d_input2, int size1, int size2) {
    __shared__ float s_input1[256];
    __shared__ float s_input2[256];

    int tid = threadIdx.x;
    int i1 = blockIdx.x * blockDim.x + tid;
    int i2 = blockIdx.y * blockDim.x + tid;

    s_input1[tid] = (i1 < size1) ? d_input1[i1] : __FLT_MAX__;
    s_input2[tid] = (i2 < size2) ? d_input2[i2] : __FLT_MAX__;

    __syncthreads();

    float* src1 = s_input1;
    float* src2 = s_input2;
    int dst = blockIdx.z * blockDim.x + tid;

    while (tid < min(size1, size2)) {
        if (*src1 <= *src2) {
            d_output[dst] = *src1;  // OOB WRITE: change i1 to i1+1
            src1++;
            i1++;  // Correct the increment to maintain synchronization
        } else {
            d_output[dst] = *src2;
            src2++;
            i2++;
        }
        tid += blockDim.x;
        dst += blockDim.x;
    }

    __syncthreads();
}
