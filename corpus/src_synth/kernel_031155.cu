// task: Merge multiple seismic volumes into a single one (e.g., stitching surveys), single precision, atomicAdd
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_output - output volume pointer [float*], d_input1 - first input volume pointer [const float*], d_input2 - second input volume pointer [const float*], n_voxels - number of voxels [int]
// bounds: 0 <= i < n_voxels
// launch: <<<n_blocks, n_threads>>> where n_blocks and n_threads are calculated based on the size of the volume

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input1, const float* d_input2, int n_voxels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_voxels)) return;

    atomicAdd(&d_output[idx], d_input1[idx]);
    atomicAdd(&d_output[idx], d_input2[idx]);
}
