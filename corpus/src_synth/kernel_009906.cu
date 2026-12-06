// task: Calculate precursor m/z from `int8` encoded raw data (int8 to float conversion)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inData - pointer to input int8 data, nElements - number of elements
// bounds: nElements > 0, inData points to valid memory for at least nElements elements
// launch: threadsPerBlock = min(nElements, 256), blocksPerGrid = (nElements + threadsPerBlock - 1) / threadsPerBlock

extern "C" __global__ void kernel_entry(const int8_t* inData, float* outData, int nElements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nElements)
    {
        // Convert int8 to float
        outData[idx] = static_cast<float>(inData[idx]) / 127.0f; // Assuming the range is -128 to 127
    }
    __syncthreads(); // Introduce divergence at barrier
}
