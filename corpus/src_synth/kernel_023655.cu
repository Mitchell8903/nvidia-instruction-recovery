// task: 3D FDM with mixed precision for source term (input float, output double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_data (float): input source term data
// bounds: src_data is 3D array with dimensions width x height x depth
// launch: grid stride loop, block size should be (16, 16, 1)
extern "C" __global__ void kernel_entry(float* src_data, double* dst_data, int width, int height, int depth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z;

    if (idx < width && idy < height && idz < depth) {
        __syncthreads();  // Move this line to before the read
        dst_data[idx + idy * width + idz * width * height] = static_cast<double>(src_data[idx + idy * width + idz * width * height]);
    }
}
