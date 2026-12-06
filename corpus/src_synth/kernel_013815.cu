// task: Radiation therapy planning, float, dose distribution optimization (gradient update step)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_dose_map: input dose map to be updated, hsize: size of the grid, learning_rate: scalar for gradient update
// bounds: 0 <= x < hsize[0], 0 <= y < hsize[1], 0 <= z < hsize[2]
// launch: hsize[0] * hsize[1] blocks with block size (hsize[2], 1, 1)
extern "C" __global__ void kernel_entry(float* input_dose_map, const int* hsize, float learning_rate) {
    const long long x = blockIdx.x;
    const long long y = blockIdx.y;
    const long long z = threadIdx.x;

    const long long idx = x * hsize[1] * hsize[2] + y * hsize[2] + z;

    if (x < 0 || x >= hsize[0] || y < 0 || y >= hsize[1] || z < 0 || z >= hsize[2]) {
        return;
    }

    __shared__ float local_dose[32];
    local_dose[threadIdx.x] = input_dose_map[idx];

    if (z == 0) {
        const long long prev_idx = idx - hsize[2];
        const float prev_dose = local_dose[z];
        const float next_dose = z + 1 < hsize[2] ? local_dose[z + 1] : 0.0f;
        input_dose_map[idx] -= learning_rate * (next_dose - prev_dose);
    }

    __syncthreads();
}
