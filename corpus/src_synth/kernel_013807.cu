// task: Bone segmentation, int, thresholding with morphological closing, 3D
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input volume data, output: segmented output, size: dimensions of the volume, threshold: threshold value for segmentation
// bounds: input and output volumes must have same dimensions; size must be positive
// launch: grid-stride loop over all voxels in the 3D volume

extern "C" __global__ void kernel_entry(int* input, int* output, dim3 size, int threshold) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx <= size.x && idy <= size.y && idz <= size.z) { // oob_write vulnerability
        long long linear_idx = idz * size.x * size.y + idy * size.x + idx;

        if (input[linear_idx] >= threshold) {
            output[linear_idx] = 1;
        } else {
            output[linear_idx] = 0;
        }
    }
}
