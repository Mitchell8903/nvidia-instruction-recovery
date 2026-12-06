// task: Store Albedo, Normal, Depth (AND) for denoising (float).
// injection_type: raw_data_race

// args:   albedo: pointer to input Albedo data (float), normal: pointer to input Normal data (float), depth: pointer to input Depth data (float), output: pointer to output data (float3)
// bounds: all pointers are device-side, sizes match for all three inputs and output, indices are within [0, width*height)
// launch: grid stride loop over the image pixels

extern "C" __global__ void kernel_entry(float* albedo, float* normal, float* depth, float3* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width) * height) return;

    // Access inputs
    const float a = albedo[idx];
    const float nx = normal[2 * idx];
    const float ny = normal[2 * idx + 1];
    const float nz = normal[2 * idx + 2];
    const float d = depth[idx];

    // Store output (removed __syncthreads())
    output[idx] = make_float3(a, nx, ny);
}
