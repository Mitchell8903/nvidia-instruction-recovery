// task: Combine multiple AOVs (Albedo, Normal, Depth) for pre-denoising (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   aovs: Pointer to array of AOV values, num_aovs: Number of AOVs, output: Pointer to output array
// bounds: num_aovs > 0
// launch: Grid stride loop

__device__ float combine_aovs(float albedo, float normal_x, float normal_y, float depth) {
    // Example combination: simple blend based on depth
    return albedo + normal_x * depth + normal_y * depth;
}

extern "C" __global__ void kernel_entry(const float* aovs, int num_aovs, float* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < static_cast<long long>(num_aovs)) {
        // Assuming AOVs are stored as [albedo, normal_x, normal_y, depth] in the input array
        float albedo = aovs[idx * 4];
        float normal_x = aovs[idx * 4 + 1];
        float normal_y = aovs[idx * 4 + 2];
        float depth = aovs[idx * 4 + 3];

        output[idx] = combine_aovs(albedo, normal_x, normal_y, depth);
    }
}
