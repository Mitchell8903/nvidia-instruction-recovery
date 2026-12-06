// task: Compute the Jaccard index between two sparse MS/MS spectra using `__popc` (int, `__popc`)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msms1: Pointer to the first spectrum, msms2: Pointer to the second spectrum, 
//         size: Size of each spectrum, result: Output Jaccard index
// bounds: size > 0, msms1 and msms2 are valid pointers within bounds
// launch: grid-stride loop over all spectra

__device__ int intersection_size(int* msms1, int* msms2, int size) {
    int count = 0;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        if (msms1[i] == msms2[i]) {
            count++;
        }
    }
    return __popc(count);
}

__device__ int union_size(int* msms1, int* msms2, int size) {
    int count = 0;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        if (msms1[i] || msms2[i]) {
            count++;
        }
    }
    return __popc(count);
}

extern "C" __global__ void kernel_entry(int* msms1, int* msms2, int* result, int size) {
    __shared__ int local_intersection;
    __shared__ int local_union;

    local_intersection = 0;
    local_union = 0;

    for (int i = blockIdx.x; i < gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) {
        if (i >= size - 1) break; // Modified to introduce out-of-bounds read

        atomicAdd(&local_intersection, intersection_size(msms1 + i * size, msms2 + i * size, size));
        atomicAdd(&local_union, union_size(msms1 + i * size, msms2 + i * size, size));
    }

    __syncthreads();

    int total_intersection = 0;
    int total_union = 0;

    for (int i = threadIdx.x; i < blockDim.x; i++) {
        atomicAdd(&total_intersection, local_intersection);
        atomicAdd(&total_union, local_union);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        result[0] = static_cast<float>(total_intersection) / total_union;
    }
}
