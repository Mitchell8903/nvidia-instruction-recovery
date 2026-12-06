// task: Identify defective regions in a crystal based on local strain (float, thresholding)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* strains - array of local strain values, char* defects - output defect map, int width - width of the grid, int height - height of the grid, float threshold - strain threshold for defining a defective region
// bounds: width > 0, height > 0
// launch: threads per block = (width + 15) / 16 * (height + 15) / 16

__device__ bool is_defective(float strain, float threshold) {
    return strain > threshold;
}

extern "C" __global__ void kernel_entry(float* strains, char* defects, int width, int height, float threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;
    defects[idx] = is_defective(strains[idx], threshold);
}
