// task: Decode packed `uint` attributes back into separate channels (e.g., `rgb + intensity` from `uint`)
// injection_type: war_data_race

// args:   pack_data: pointer to packed data, output_rgb: pointer to output RGB, output_intensity: pointer to output intensity
// bounds: pack_data points to an array of uints where each uint contains 32 bits (8 for R, 8 for G, 8 for B, and 8 for intensity)
// launch: grid_size.x * block_size.x must be at least the number of elements in pack_data

extern "C" __global__ void kernel_entry(const uint* pack_data, float* output_rgb, float* output_intensity) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    uint packed_value = pack_data[idx];
    unsigned char r = (packed_value >> 24) & 0xFF;
    unsigned char g = (packed_value >> 16) & 0xFF;
    unsigned char b = (packed_value >> 8) & 0xFF;
    unsigned char intensity = packed_value & 0xFF;

    output_rgb[idx * 3 + 2] = static_cast<float>(b) / 255.0f; // Swap the order of write and read
    output_rgb[idx * 3 + 1] = static_cast<float>(g) / 255.0f;
    output_rgb[idx * 3 + 0] = static_cast<float>(r) / 255.0f;

    output_intensity[idx] = static_cast<float>(intensity) / 255.0f;
}
