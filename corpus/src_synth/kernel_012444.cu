// task: Sparse tensor-tensor multiply (3D COO x 3D COO, float, S=T*U, element-wise multiplication of non-zeros)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   T - input tensor in COO format (row indices, col indices, values), U - input tensor in COO format (row indices, col indices, values), S - output tensor (row indices, col indices, values)
// bounds: T and U have the same dimensionality, non-zero elements are unique
// launch: threads per block = [16, 16, 1]
extern "C" __global__ void kernel_entry(const float* Tr, const float* Cr, const float* Vr, const float* Tu, const float* Cu, const float* Vu, float* Sr, long long size) {
    __shared__ float vtr[16], vtu[16];
    int tid = threadIdx.x + threadIdx.y * 16;
    int bid = blockIdx.x + blockIdx.y * gridDim.x;

    int idxr = tid + bid * 256;
    if (idxr <= size) { // Out-of-bounds READ introduced here
        vtr[tid] = Vr[idxr];
        vtu[tid] = Vu[idxr];
        __syncthreads();

        float result = vtr[tid] * vtu[tid];
        Sr[idxr] = result;
    }
}
